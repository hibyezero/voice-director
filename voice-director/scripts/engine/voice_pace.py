"""Selective reference-side pace correction for Mandarin narration."""
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def make_reference(source, folder, factor, ffmpeg):
    """Private, short-lived derivative. Never modify the selected reference."""
    if factor not in (.90, .95):
        raise ValueError("未知参考语速")
    with tempfile.NamedTemporaryFile(dir=folder, prefix="ref-pace-", suffix=".wav",
                                     delete=False) as handle:
        path = Path(handle.name)
    try:
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source),
                        "-af", f"atempo={factor:.2f}", "-c:a", "pcm_s16le", str(path)],
                       timeout=30, check=True, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if abs(sf.info(path).duration * factor - sf.info(source).duration) > .12:
            raise ValueError("参考音时长异常")
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def measure(take):
    # Count spoken units, never punctuation, silence or the characters in a tag.
    text = take["spoken"]
    if re.search(r"[\[\]…？！?!]|嗯|呃", text):
        return None
    latin = re.findall(r"[A-Za-z]+", text)
    if any(len(w) != 1 for w in latin):
        return None
    count = len(re.findall("[一-龥]", text))
    if count < 8 or len(latin) > count / 3 or re.search(r"\d", text):
        return None
    x, sr = sf.read(take["processed"], dtype="float32", always_2d=True)
    step = sr // 100
    if len(x) < sr or step == 0:
        return None
    windows = x[:len(x) // step * step].reshape(-1, step * x.shape[1])
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    active = np.flatnonzero(rms > np.percentile(rms, 95) * .05)
    if not active.size:
        return None
    gaps = np.diff(active) - 1
    frames = active[-1] + 1 - active[0] - gaps[gaps >= 16].sum()
    seconds = float(frames * step / sr)
    return round((count + len(latin)) / seconds, 3) if seconds >= 1.0 else None


def requests(rates, lines, groups, limit):
    valid = [r for r in rates if r is not None]
    if len(valid) < 4:
        return {}
    typical = statistics.median(valid)
    todo = {}
    for i, (rate, line, group) in enumerate(zip(rates, lines, groups, strict=True)):
        if (rate is None or line.get("lock") or line.get("focus")
                or len(group) >= limit):
            continue
        nearby = [r for j, r in enumerate(rates[max(0, i-2):i+3], max(0, i-2))
                  if j != i and r is not None]
        if not nearby:
            continue
        # A run of similarly fast sentences must not raise its own threshold.
        target = min(typical, (.75 * typical + .25 * statistics.median(nearby)))
        if rate > target * 1.055:
            todo[i] = (.90 if rate >= target * 1.09 else .95, target)
    return todo


def refine(studio, lines, picks, groups, out, seed, limit, phone_state, usable):
    """Compare against a fixed first pass. Never rerank non-target takes."""
    if len(lines) < 4 or limit < 2 or all(x.get("lock") for x in lines):
        return
    rates = [measure(p) for p in picks]
    todo = requests(rates, lines, groups, limit)
    audit = studio.counts["pace"] = dict(before=rates, after=rates.copy(), attempts=[])
    pending = {}
    # One server at a time, with at most two reference switches and one readback.
    for i, (factor, target) in sorted(todo.items(), key=lambda item: item[1][0]):
        old = picks[i]
        if phone_state(old) == "retry" or old.get("audit", {}).get("needs_listen"):
            continue
        row = dict(line=i+1, target=round(target, 3), reference_tempo=factor)
        audit["attempts"].append(row)
        try:
            alt = studio.take(lines[i], old["take"]-1, seed, reference_tempo=factor)
            groups[i].append(alt)
            alt["acoustic_gate"] = usable(alt["metrics"])
            if not alt["acoustic_gate"]:
                row["decision"] = "acoustic_reject"
                continue
            studio.process(alt, lines[i].get("tempo", .95))
            pending[i] = (alt, row)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            row.update(decision="keep_original", error=type(exc).__name__)
    audit["attempts"].sort(key=lambda r: r["line"])
    if not pending:
        return
    try:
        studio.listen([r for r, _ in pending.values()], out, "pace_check")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        for _, row in pending.values():
            row.update(decision="keep_original", error=type(exc).__name__)
        return
    better = {}
    for i, (alt, row) in sorted(pending.items()):
        if (not alt.get("matched") or alt.get("audit", {}).get("needs_listen")
                or phone_state(alt) == "retry"
                or (phone_state(picks[i]) == "supports" and phone_state(alt) != "supports")):
            row["decision"] = "readback_reject"
            continue
        new = row["candidate"] = measure(alt)
        target = row["target"]
        old = rates[i]
        if new is None or new < .92 * target or abs(new-target) >= abs(old-target):
            row["decision"] = "pace_reject"
            continue
        better[i] = new

    # Judge consecutive rushed phrases together. Either end may be normal.
    def jumps(values):
        return sum(abs(x-y) for x,y in zip(values,values[1:])
                   if x is not None and y is not None)
    for i in better:
        if i-1 in better:
            continue
        stop = i+1
        while stop in better:
            stop += 1
        left = max(0, i-1)
        before = rates[left:stop+1]
        after = [better.get(j, r) for j,r in enumerate(before, left)]
        accept = jumps(after) <= jumps(before)
        for j in range(i, stop):
            alt, row = pending[j]
            row["decision"] = "selected" if accept else "pace_reject"
            if accept:
                picks[j] = alt
                audit["after"][j] = better[j]
