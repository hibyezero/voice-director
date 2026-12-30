"""Video voice only. A text match never means pronunciation passed."""
import json
from pathlib import Path
import re
import os
import time
import numpy as np
from scipy import signal
if __package__:
    from . import voice_vocab as vocab
else:
    import voice_vocab as vocab

HERE = Path(__file__).resolve().parent
ASR = Path(os.environ.get("VD_ASR_PY",__import__("sys").executable))
# Read the same vocabulary in every adapter. Audio calibration is voice-specific.
TERMS = json.loads((HERE / "voice_terms.json").read_text(encoding="utf-8-sig"))


LOOKUP = {k.casefold():k for k in TERMS if k.isascii()}
# Spaces that the ASR inserts at established component boundaries are allowed.
PARTS = {"OpenAI":["Open","A","I"], "ChatGPT":["Chat","G","P","T"],
         "GitHub":["Git","Hub"], "DeepSeek":["Deep","Seek"], "FFmpeg":["F","F","M","peg"],
         "Gmail":["G","mail"],"PyTorch":["Py","Torch"],"NumPy":["Num","Py"]}


def _pattern(key):
    if not key.isascii():
        return (r"(?<![晒晾烘风吹])" if key.startswith("干") else "") + key
    pieces = PARTS.get(key, list(key) if key.isupper() else [key])
    token = r"[ \t]*".join(re.escape(s) for s in pieces)
    return r"(?<![A-Za-z0-9_])" + token + r"(?![A-Za-z0-9_])"

PAT = re.compile("|".join(_pattern(k) for k in sorted(TERMS, key=len, reverse=True))
                 + r"|[A-Za-z]+[A-Za-z0-9_]*",re.I|re.ASCII)
TECH = re.compile(r"https?://[^\s，。！？；]+|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9_.-]+|\x60[^\x60]+\x60|[A-Za-z]:[\\/][^\s，。！？；]+")


def plan(text, engine='baba', *, check_numbers=False, literal_han=False):
    targets = []
    def sub(m):
        key = "".join(m[0].split())
        key = LOOKUP.get(key.casefold(),key)
        if engine in ("baba","ming"):
            tail=m.string[m.end():]
            if key.lower()=="ti" and not re.match(r"[a-zA-Z0-9_]",tail) and vocab.normalized(m.string[:m.end()]).endswith("钛"):
                targets.append({"key":"钛", "listen":"tài", "source":key})
                return m[0]
            if (key in ("US","HK") and re.match(r"\$\s*\d",tail)) or (re.fullmatch(r"[vV]\d+",key) and re.match(r"\.\d",tail)):
                return m[0]
        entry = TERMS.get(key, {})
        spoken = entry.get("engines", {}).get(engine, entry.get("say", m[0]))
        listen = entry.get("listen", "听审原词")
        check = {"key": key, "listen": listen}
        phones = vocab.reference(key)
        if phones:
            check["cmu"] = phones
        targets.append(check)
        # The director handles these two terms with positional hints. Other
        # dictionary readings (including any future Chinese terms) stay active.
        return m[0] if literal_han and key in ("一行代码","命令行") else spoken
    def annotate(chunk):
        s = PAT.sub(sub,chunk)
        if engine in ("baba","ming"):
            # A short break keeps the initial of 密钥 and final /ks/ of Codex audible.
            s = re.sub(r"(?<![a-zA-Z0-9])A P I\s*(?=密钥)","A P I、",s)
            s = re.sub(r"(?<![a-zA-Z0-9])Codex\s*(?=C L I(?![a-zA-Z]))","Codex，",s,flags=re.I)
        return re.sub(r"(?<![a-zA-Z0-9])G P T-(?=\d)", "G P T ", s)
    chunks, pos = [], 0
    for match in TECH.finditer(text):
        chunks.extend([annotate(text[pos:match.start()]), match[0]])
        pos = match.end()
    chunks.append(annotate(text[pos:]))
    spoken = "".join(chunks)
    if check_numbers:
        targets.extend(vocab.number_target(TECH.sub("",spoken)))
    return spoken, targets


def hear(paths, folder, name, *, backend=None):
    if not paths:
        return []
    if __package__:
        from .voice_pool import pool
    else:
        from voice_pool import pool
    job = folder / (name + ".json")
    job.write_text(json.dumps([str(Path(p).resolve()) for p in paths]), encoding="utf8")
    mode = backend or os.getenv("VOICE_ASR_BACKEND", "auto")
    info = pool.request(ASR, HERE / "voice_readback.py", job, len(paths), mode)
    job.with_suffix(".readback.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf8")
    result = json.loads(job.with_suffix(".result").read_text(encoding="utf8"))
    if len(result) != len(paths):
        raise ValueError("Missing recognition results")
    return result


def shao_pitch(y, sr, a, b):
    # '少花': do not require a full rising tail on a connected third tone.
    if not .08 <= b-a <= .55:
        return {}
    seq = []
    sos = signal.butter(3, 600, fs=sr, output="sos")
    for t in np.arange(a + (b-a)*.38, b+.034, .008):
        x = y[max(0,round((t-.017)*sr)):round((t+.017)*sr)]
        if len(x) < .03*sr:
            continue
        x = signal.sosfilt(sos, x)
        x -= x.mean()
        if x.std() < .005:
            continue
        r = signal.correlate(x,x)[len(x)-1:]/np.arange(len(x),0,-1)
        lo = int(sr/212)
        k = lo + np.argmax(r[lo:int(sr/80)])
        if r[k] > .55*r[0]:
            seq.append(round(sr/k))
    if len(seq) < 7:
        return {}
    first, low, last = [int(np.median(v)) for v in np.array_split(seq,3)]
    return dict(hz=[first, low, last], falling=first >= 145 and first > low > last and last < .88*first)


def _features(y, sr):
    # Time/frequency envelope for matching known takes, not a general phoneme classifier.
    _, _, s = signal.stft(y, fs=sr, nperseg=int(sr*.025), noverlap=int(sr*.015))
    v = np.array([np.linalg.norm(x,axis=0) for x in np.array_split(abs(s[:140]), 20)])
    v = np.log1p(100*v/(v.max()+1e-9))
    v -= v.mean(axis=1,keepdims=True)
    return v / (np.linalg.norm(v)+1e-9)


def read_pcm(path):
    from scipy.io import wavfile
    sr, y = wavfile.read(path)
    if y.dtype.kind == "i":
        y = y.astype(float) / (1 << (8*y.itemsize-1))
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        from math import gcd
        d = gcd(sr,16000)
        y = signal.resample_poly(y,16000//d,sr//d)
    return y, 16000


def astra_reference(y, sr, a, b):
    base = HERE.parent / "projects/shipfirst-practice/大睡理论-1224/film/retuned/review"
    scores = {}
    for label in ("before", "after"):
        path = base / f"12_{label}.wav"
        if not path.is_file():
            return {}
        ref, rs = read_pcm(path)
        target = _features(ref[round(rs*2.996):round(rs*3.756)], rs)
        best = 0.
        for t in np.arange(max(0,a-.65), min(len(y)/sr-.63,b+.11), .01):
            for duration in (.72,.76,.80):
                clip = y[round(sr*t):round(sr*(t+duration))]
                if len(clip)<sr*.62:
                    continue
                v = _features(clip, sr)
                best = max(best, float((target*signal.resample(v,target.shape[1],axis=1)).sum()))
        scores[label] = round(best,3)
    return scores


# Qwen sometimes switches script mid-batch. These pairs are one-to-one, so
# matching them preserves the original word offsets and raw recognition.
SCRIPT_VARIANTS = str.maketrans("點時間", "点时间")


def inspect(path, targets, row, *, engine="baba"):
    y, sr = read_pcm(path)
    items = []
    units = row["words"]
    if not row["heard"].strip() or not units:
        return {"retry":False,"unavailable":"empty_readback","checks":targets}
    merged = "".join("".join(w[0].split()) for w in units).casefold()
    offset = [i for i,w in enumerate(units) for ch in w[0].casefold() if not ch.isspace()]
    cursor = {}
    for target in targets:
        if target.get("kind") == "numbers":
            items.append(vocab.number_check(target,row["heard"]))
            continue
        key = target["key"]
        t = {**target, "finding":"listen"}
        items.append(t)
        needle = key.casefold()
        pos = merged.translate(SCRIPT_VARIANTS).find(needle.translate(SCRIPT_VARIANTS), cursor.get(needle,0))
        if key.isascii() and key in TERMS and not re.search(
                _pattern(key), row["heard"], re.I):
            pos = -1
        if pos < 0:
            if key in TERMS and key.isascii():
                t["finding"] = "transcript_mismatch"
            continue
        cursor[needle] = pos+len(needle)
        i = offset[pos]
        a,b = units[i][1:]
        t["at"] = [a,units[offset[pos+len(needle)-1]][2]]
        if engine == "baba" and key.startswith("少花"):
            t.update(shao_pitch(y,sr,a,b))
            if t.get("falling"):
                t["finding"] = "possible_shao4"
        if key=="Astra":
            if (not re.search(r"(?<![A-Za-z])astra(?![A-Za-z])", row["heard"], re.I)
                or offset[pos+len(needle)-1] != i):
                t["finding"] = "word_not_confirmed"
                continue
            if engine != "baba":
                continue
            scores = astra_reference(y,sr,a,b)
            t["similarity"] = scores
            if not scores:
                t["reference_unavailable"] = True
            if scores and scores["before"]>.80 and scores["before"]>scores["after"]+.15:
                t["finding"] = "matches_previous_misread"
    return dict(heard=row["heard"], checks=items,
                needs_listen=any(t["finding"]=="unverified_digits" for t in items),
                retry=any(t["finding"] not in ("listen","unverified_digits") for t in items))

def auditable(rows, folder, name, *, engine="baba"):
    if not rows:
        return []
    try:
        readings = hear([p for p,_ in rows], folder, name)
        return [inspect(path, targets, read, engine=engine)
                for (path, targets), read in zip(rows, readings)]
    except Exception as exc:
        # Missing recognition is not a success. Never retry speech for an engine failure.
        return [{"retry":False,"unavailable":type(exc).__name__, "checks":t} for _,t in rows]


def may_replace(original, candidate):
    if not original.get("retry") or candidate.get("retry") or candidate.get("unavailable"):
        return False
    # A candidate must not silently change the rest of the sentence, especially a negation.
    def other_words(text):
        return re.sub(r"[^\u3400-\u9fff0-9]", "", text)
    if not candidate.get("heard"):
        return False
    if candidate.get("needs_listen"):
        return False
    old, new = original["heard"], candidate["heard"]
    if any(t.get("finding")=="number_mismatch" for t in original.get("checks", [])):
        expected = [t["expected"] for t in original["checks"] if t.get("kind")=="numbers"]
        if expected != [vocab.numbers(new)]:
            return False
        strip = lambda text: vocab.NUM.sub("0",vocab.normalized(text))
        old,new = strip(old),strip(new)
    if other_words(new) != other_words(old):
        return False
    for item in candidate["checks"]:
        if item.get("kind")=="numbers" and item.get("finding")=="listen":
            continue
        if "at" not in item or item["at"][1] <= item["at"][0]:
            return False
        if item.get("reference_unavailable"):
            return False
        if item["key"].startswith("少花") and not item.get("hz"):
            return False
    return True


def retry_text(spoken, checks, engine="baba"):
    for item in checks:
        if item.get("finding") == "listen":
            continue
        key = item["key"]
        entry = TERMS.get(key, {})
        alternate = entry.get("retry_engines", {}).get(engine, entry.get("retry"))
        if alternate:
            spoken = re.sub(_pattern(key), lambda m: alternate, spoken)
            spoken = spoken.replace("，，","，")
    return spoken


def choose(records, work, srv, metrics, gate, normalize, max_chunk, retry_limit, fast):
    ids = [i for i,r in records.items() if r["targets"]]
    if fast:
        for i in ids:
            records[i]["audit"] = {"unavailable":"draft", "checks":records[i]["targets"]}
        return
    batch = [(Path(records[i]["best_path"]),records[i]["targets"]) for i in ids]
    more = []
    if batch and hasattr(srv, "before_readback"):
        srv.before_readback()
    for i, result in zip(ids,auditable(batch,work,"listen")):
        r = records[i]
        r["audit"] = result
        if not result["retry"]:
            continue
        # Reuse already generated takes when the acoustic gate has consumed the budget.
        alternatives = [a for a in r["attempts"] if a["seed"]!=r["best_seed"] and gate(a["metrics"])]
        while len(r["attempts"]) <= retry_limit:
            seed = max(a["seed"] for a in r["attempts"]) + 37
            path = work / "cands" / f"seg{i:02d}_s{seed}.wav"
            spoken = retry_text(r["spoken"], result["checks"])
            start = time.perf_counter()
            srv.synthesize(spoken,path,seed=seed,normalize=normalize,max_chunk_chars=max_chunk)
            take = dict(seed=seed,path=str(path),metrics=metrics(path),reason="pronunciation",
                        spoken=spoken,wall=round(time.perf_counter()-start,2))
            r["attempts"].append(take)
            if gate(take["metrics"]):
                alternatives.insert(0,take)
                break
        more.extend((i, a) for a in alternatives)
    batch = [(Path(a["path"]),records[i]["targets"]) for i,a in more]
    if batch and hasattr(srv, "before_readback"):
        srv.before_readback()
    for (i,a), result in zip(more,auditable(batch,work,"recheck")):
        a["audit"] = result
        r = records[i]
        if not may_replace(r["audit"], result):
            continue
        r.update(previous_audit=r["audit"],audit=result,best_seed=a["seed"],best_path=a["path"],
                 best_metrics=a["metrics"],spoken=a.get("spoken",r["spoken"]))


def report(wav, records, timeline, *, engine="baba"):
    rows = []
    for i, tl in enumerate(timeline,1):
        r=records[i]
        if "audit" not in r:
            continue
        a=r["audit"]
        state="unverified" if "unavailable" in a or a.get("needs_listen") else ("flagged" if a["retry"] else "listen")
        rows.append(dict(sentence=r.get("number",i), start=tl["start"], duration=tl["dur"], text=r["text"],
                         spoken=r["spoken"],seed=r["best_seed"], status=state, evidence=a,
                         prior=r.get("previous_audit"), retry_issue=r.get("retry_issue"),
                         rejected=r.get("rejected_audit")))
    import hashlib
    if rows or wav.with_suffix(".pronunciation.json").exists():
        with wav.open("rb") as audio:
            sha = hashlib.file_digest(audio, "sha256").hexdigest()
        pending = [r for r in rows if r["status"]!="listen" and r["evidence"].get("unavailable")!="draft"]
        if pending and engine in ("baba","ming") and wav.suffix.lower()==".wav":
            import soundfile as sf
            folder = wav.parent/(wav.stem+".review-"+sha[:12])
            folder.mkdir(exist_ok=True)
            with sf.SoundFile(wav) as audio:
                for index, r in enumerate(pending,1):
                    start = max(0,round((float(r["start"])-.08)*audio.samplerate))
                    audio.seek(min(start,len(audio)))
                    samples=audio.read(round((float(r["duration"])+.16)*audio.samplerate),dtype="float32")
                    if len(samples):
                        clip=folder/f"listen-{index:03d}.wav"
                        sf.write(clip,samples,audio.samplerate,subtype="PCM_16")
                        r["listen_clip"]=clip.relative_to(wav.parent).as_posix()
        data = dict(engine=engine, audio_sha256=sha,
                    scope="clip-relative evidence, not listening approval", sentences=rows)
        dest = wav.with_suffix(".pronunciation.json")
        dest.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
        print(f"[审音] {len(rows)} 句待听，疑点或未核验段号 {[r['sentence'] for r in rows if r['status']!='listen']} | {dest}")
    return rows
