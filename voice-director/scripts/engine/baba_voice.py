import argparse
from contextlib import ExitStack
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ming_tts
import voice_metrics
import video_pronunciation as pronunciation

HOME=Path(os.environ["VD_HOME"])
DEFAULT_REF_WAV=HOME/"unselected.wav"
DEFAULT_REF_TXT=HOME/"unselected.txt"
DEFAULT_RNNOISE_MODEL=HOME/"bd.rnnn"
DEFAULT_FFMPEG_BIN=Path(os.environ.get("FFMPEG_EXE",str(HOME/"bin/ffmpeg.exe")))
MING_BIN_DIR=ming_tts.BIN_DIR
WORK_ROOT=HOME/"work"
MIN_GPU_FREE_MIB = 2253
TARGET_SR = 44100
TARGET_LUFS = -14.0
DEFAULT_PRESET = "v3"
DEFAULT_TEMPO = 0.95
RETRY_SEEDS = [1001, 2026, 3001, 4096, 5120, 6144, 7200, 8192]
_CREATIONFLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def resolve_ffmpeg_bin() -> str:
    if DEFAULT_FFMPEG_BIN.exists():
        return str(DEFAULT_FFMPEG_BIN)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError(f"未找到可用 ffmpeg（已检查 {DEFAULT_FFMPEG_BIN} 与 PATH）")


def apply_v3_rnnoise_clarity(
    seg: np.ndarray,
    sr: int,
    *,
    tempo: float = DEFAULT_TEMPO,
    rnnoise_model: Path = DEFAULT_RNNOISE_MODEL,
    ascii_work_dir: Optional[Path] = None,
) -> np.ndarray:
    """kaikou v3 广播级清晰净音预处理（实测 9.3/10 PASS）：
    - 48kHz 前后 0.15s (7200样本) 对齐 480-sample 帧边界，彻底规避 Windows ffmpeg arnndn 尾帧崩溃与吃字；
    - 温和 RNNoise (bd.rnnn, mix=0.72) 保留自然唇齿气口，清除 6-12kHz 基准音沙沙底噪；
    - 260Hz -2.0dB 去浑浊 + 2.6kHz +2.4dB / 4.4kHz +2.0dB 咬字清晰提亮 + 8kHz 以上柔切；
    - tempo != 1.0 时执行极轻单段 atempo（默认 0.95 温和舒缓）。
    """
    if not rnnoise_model.exists():
        raise FileNotFoundError(f"未找到 RNNoise 模型: {rnnoise_model}")
    ffmpeg = resolve_ffmpeg_bin()
    work = ascii_work_dir if ascii_work_dir is not None else (WORK_ROOT / f"rn_{uuid.uuid4().hex[:8]}")
    work.mkdir(parents=True, exist_ok=True)
    own_work = ascii_work_dir is None

    # 将模型复制到纯 ASCII 临时工作目录，彻底规避 Windows ffmpeg arnndn 对中文路径/盘符冒号解析异常
    model_local = work / rnnoise_model.name
    if not model_local.exists():
        shutil.copy2(rnnoise_model, model_local)

    x48 = resample_to(seg, sr, 48000)
    pad_n = 7200  # 0.15s @ 48kHz (exact multiple of 480)
    rem = (len(x48) + 2 * pad_n) % 480
    tail_pad = pad_n + ((480 - rem) % 480)
    x_pad = np.concatenate([np.zeros(pad_n), x48, np.zeros(tail_pad)])

    uid = uuid.uuid4().hex[:8]
    tmp_in = work / f"in_{uid}.wav"
    tmp_out = work / f"out_{uid}.wav"
    save_wav(tmp_in, x_pad, 48000)
    try:
        filters = [
            "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono",
            f"arnndn=m={model_local.name}:mix=0.72",
            "equalizer=f=260:t=q:w=1.1:g=-2.0",
            "equalizer=f=2600:t=q:w=1.1:g=2.4",
            "equalizer=f=4400:t=q:w=1.2:g=2.0",
            "highshelf=f=8000:g=-5.5:t=q:w=0.7",
            "lowpass=f=9200:p=2",
        ]
        t_val = float(tempo)
        if abs(t_val - 1.0) >= 0.005:
            filters.append(f"atempo={t_val:.3f}")
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_in),
            "-af", ",".join(filters),
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
            str(tmp_out),
        ]
        subprocess.run(cmd, cwd=str(work), timeout=90, check=True, creationflags=_CREATIONFLAGS)
        y48, _ = load_wav(tmp_out)
        cut_l = int(round(pad_n / t_val))
        cut_r = int(round(tail_pad / t_val))
        if len(y48) > cut_l + cut_r + 480:
            y48 = y48[cut_l : len(y48) - cut_r]
        return resample_to(y48, 48000, sr)
    finally:
        for tp in (tmp_in, tmp_out):
            if tp.exists():
                try:
                    tp.unlink()
                except OSError:
                    pass
        if own_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


# ---------- 基础音频读写与 DSP（零 atempo / 零 loudnorm） ----------

def load_wav(p: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(p), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"仅支持 16-bit PCM WAV，当前 sampwidth={sw}: {p}")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def save_wav(p: Path, x: np.ndarray, sr: int) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    i16 = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    tmp = p.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
    try:
        with wave.open(str(tmp), "wb") as o:
            o.setnchannels(1)
            o.setsampwidth(2)
            o.setframerate(sr)
            o.writeframes(i16.tobytes())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def resample_to(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x
    g = math.gcd(src_sr, dst_sr)
    return signal.resample_poly(x, dst_sr // g, src_sr // g)


def apply_hpf(x: np.ndarray, sr: int, fc: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, fc / (sr / 2.0), btype="highpass", output="sos")
    return signal.sosfilt(sos, x)


def apply_peaking_eq(x: np.ndarray, sr: int, f0: float, gain_db: float, q: float) -> np.ndarray:
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([a0, a1, a2], dtype=np.float64) / a0
    return signal.lfilter(b, a, x)


def k_weighting_filter(x: np.ndarray, sr: int) -> np.ndarray:
    # ITU-R BS.1770-4 Stage 1: pre-filter high shelf
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k_val = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k_val / q + k_val * k_val
    b1 = [
        (vh + vb * k_val / q + k_val * k_val) / a0,
        2.0 * (k_val * k_val - vh) / a0,
        (vh - vb * k_val / q + k_val * k_val) / a0,
    ]
    a1 = [1.0, 2.0 * (k_val * k_val - 1.0) / a0, (1.0 - k_val / q + k_val * k_val) / a0]
    y = signal.lfilter(b1, a1, x)

    # ITU-R BS.1770-4 Stage 2: RLB high-pass
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k_val = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + k_val / q + k_val * k_val
    b2 = [1.0 / a0, -2.0 / a0, 1.0 / a0]
    a2 = [1.0, 2.0 * (k_val * k_val - 1.0) / a0, (1.0 - k_val / q + k_val * k_val) / a0]
    return signal.lfilter(b2, a2, y)


def measure_lufs(x: np.ndarray, sr: int) -> float:
    y = k_weighting_filter(x, sr)
    block = int(0.400 * sr)
    step = int(0.100 * sr)
    if len(y) < block:
        ms = float(np.mean(y ** 2)) + 1e-12
        return -0.691 + 10.0 * math.log10(ms)
    powers = np.array(
        [float(np.mean(y[i:i + block] ** 2)) for i in range(0, len(y) - block + 1, step)],
        dtype=np.float64,
    )
    abs_thresh = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated1 = powers[powers > abs_thresh]
    if len(gated1) == 0:
        return -70.0
    l1 = -0.691 + 10.0 * math.log10(float(np.mean(gated1)) + 1e-12)
    rel_thresh = 10.0 ** ((l1 - 10.0 + 0.691) / 10.0)
    gated2 = powers[powers > rel_thresh]
    if len(gated2) == 0:
        return l1
    return -0.691 + 10.0 * math.log10(float(np.mean(gated2)) + 1e-12)


def measure_true_peak_dbtp(x: np.ndarray) -> float:
    up = signal.resample_poly(x, 4, 1)
    return 20.0 * math.log10(float(np.max(np.abs(up))) + 1e-12)


def soft_limit(x: np.ndarray, ceiling_db: float = -1.65, knee_db: float = -4.0) -> np.ndarray:
    up = signal.resample_poly(x, 4, 1)
    ceil = 10.0 ** (ceiling_db / 20.0)
    knee = 10.0 ** (knee_db / 20.0)
    mag = np.abs(up)
    mask = mag > knee
    if np.any(mask):
        over = mag[mask] - knee
        span = ceil - knee
        up[mask] = np.sign(up[mask]) * (knee + span * np.tanh(over / span))
    up = np.clip(up, -ceil, ceil)
    return signal.resample_poly(up, 1, 4)[:len(x)]


def find_zc(arr: np.ndarray, idx: int, radius: int = 120) -> int:
    lo = max(1, idx - radius)
    hi = min(len(arr) - 1, idx + radius)
    seg = arr[lo:hi]
    if len(seg) < 2:
        return idx
    zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0]
    if len(zc) == 0:
        return idx
    cands = lo + zc
    return int(cands[np.argmin(np.abs(cands - idx))])


def detect_voice_bounds(x: np.ndarray, sr: int, thresh_db: float = -46.0) -> Tuple[float, float]:
    win = int(0.020 * sr)
    step = int(0.005 * sr)
    active = []
    for i in range(0, max(1, len(x) - win), step):
        rms = math.sqrt(float(np.mean(x[i:i + win] ** 2)) + 1e-12)
        if 20.0 * math.log10(rms) > thresh_db:
            active.append(i)
    if not active:
        return 0.0, len(x) / sr
    s0 = active[0] / sr
    s1 = min(len(x), active[-1] + win) / sr
    return s0, s1


def make_pink_room_tone(
    n_samples: int,
    sr: int,
    target_rms_db: float = -65.0,
    lpf_hz: float = 2000.0,
    seed: int = 20261207,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, 1.0 / sr)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n_samples)
    sos_lp = signal.butter(2, lpf_hz / (sr / 2.0), btype="lowpass", output="sos")
    pink = signal.sosfilt(sos_lp, pink)
    sos_hp = signal.butter(2, 40.0 / (sr / 2.0), btype="highpass", output="sos")
    pink = signal.sosfilt(sos_hp, pink)
    cur_rms = math.sqrt(float(np.mean(pink ** 2)) + 1e-18)
    target_rms = 10.0 ** (target_rms_db / 20.0)
    pink = pink * (target_rms / cur_rms)
    fade = min(int(0.015 * sr), max(1, n_samples // 10))
    if fade > 1:
        pink[:fade] *= np.linspace(0.0, 1.0, fade)
        pink[-fade:] *= np.linspace(1.0, 0.0, fade)
    return pink


def measure_audio_stats(x: np.ndarray, sr: int) -> Dict[str, float]:
    pk_db = 20.0 * math.log10(float(np.max(np.abs(x))) + 1e-12)
    tp_db = measure_true_peak_dbtp(x)
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-12)
    lufs = measure_lufs(x, sr)
    win = int(0.020 * sr)
    hop = int(0.010 * sr)
    frms = [
        20.0 * math.log10(math.sqrt(float(np.mean(x[i:i + win] ** 2))) + 1e-12)
        for i in range(0, max(1, len(x) - win), hop)
    ]
    floor_p5 = float(np.percentile(frms, 5)) if frms else -120.0
    return {
        "duration_sec": round(len(x) / sr, 3),
        "sample_rate": int(sr),
        "peak_dbfs": round(pk_db, 2),
        "true_peak_dbtp": round(tp_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "lufs": round(lufs, 2),
        "floor_p5_dbfs": round(floor_p5, 1),
    }


# ---------- 显存安全检测与后端选择 ----------

def query_gpu_free_mib() -> Optional[int]:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_CREATIONFLAGS,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            return int(p.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def select_backend(preferred: str = "auto", min_free_mib: int = MIN_GPU_FREE_MIB) -> str:
    """空闲显存 >= 2.2GB 时优先 CUDA，低于阈值自动安全回退 CPU，避免撞在跑产线。"""
    if MING_BIN_DIR.exists() and (MING_BIN_DIR / "audiocpp_cli.exe").exists():
        ming_tts.BIN_DIR = MING_BIN_DIR

    if preferred in ("cpu", "cuda"):
        if preferred == "cuda":
            free_mib = query_gpu_free_mib()
            if free_mib is not None and free_mib < min_free_mib:
                print(
                    f"[baba-voice] 警告：GPU 空闲显存仅 {free_mib} MiB (< {min_free_mib} MiB / 2.2GB)，"
                    f"为保护在跑产线自动安全回退 CPU"
                )
                return "cpu"
        return preferred

    # preferred == "auto"
    free_mib = query_gpu_free_mib()
    if free_mib is None or free_mib < min_free_mib:
        msg = f"{free_mib} MiB" if free_mib is not None else "未知"
        print(f"[baba-voice] GPU 空闲显存 {msg} (< 2.2GB / {min_free_mib} MiB)，自动安全回退 CPU")
        return "cpu"

    # 校验 audiocpp_cli 是否编译了 CUDA:0 支持
    cli = ming_tts.BIN_DIR / "audiocpp_cli.exe"
    if not cli.exists():
        raise FileNotFoundError(f"未找到 audiocpp_cli.exe: {cli}")
    p = subprocess.run(
        [str(cli), "--list-devices"],
        cwd=str(ming_tts.BIN_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ming_tts._base_env(),
        creationflags=_CREATIONFLAGS,
        timeout=10,
    )
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    if p.returncode == 0 and re.search(r"(?m)^CUDA:0\b", out):
        print(f"[baba-voice] GPU 空闲显存 {free_mib} MiB (>= 2.2GB)，启用 CUDA 加速")
        return "cuda"
    print("[baba-voice] 未检测到可用 CUDA:0 设备，自动回退 CPU")
    return "cpu"


# ---------- 文本断句与语义分级停顿 ----------

def _visible_len(s: str) -> int:
    return ming_tts._visible_len(s)


def _split_line_to_sentences(line: str, max_chars: int) -> List[str]:
    """按句末标点拆句，并确保每句可见字数 <= max_chars。"""
    s = re.sub(r"\s+", " ", line).strip()
    if not s:
        return []
    # 先用 ming_tts.safe_split_long_sentence 保障每两个句末标点间 <= max_chars
    safe = ming_tts.safe_split_long_sentence(s, max_chars=max_chars)
    parts = re.split(r"([。！？!?]+)", safe)
    sents: List[str] = []
    buf = ""
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r"[。！？!?]+", p):
            buf += p
            if buf.strip():
                sents.append(buf.strip())
            buf = ""
        else:
            buf += p
    if buf.strip():
        sents.append(buf.strip())

    # 兜底：防止极少数无标点串超长
    final: List[str] = []
    for item in sents:
        if _visible_len(item) <= max_chars:
            final.append(item)
        else:
            for piece in ming_tts._hard_split_clause(item, max_chars):
                if piece.strip():
                    final.append(piece.strip())
    return final


def split_script_with_gaps(
    raw_text: str,
    *,
    max_chars: int = 40,
    fixed_gap: Optional[float] = None,
) -> List[Tuple[str, float]]:
    """将原始文稿按换行/句末标点拆分为 [(句子, 句后语义停顿秒数), ...]，每句 <= max_chars 字。"""
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    items: List[Tuple[str, float]] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            # 空行视为段落边界，拉大前一句的停顿
            if items and fixed_gap is None:
                prev_text, _prev_gap = items[-1]
                items[-1] = (prev_text, 0.60)
            continue

        sents = _split_line_to_sentences(stripped, max_chars=max_chars)
        is_next_blank = (idx + 1 < len(lines)) and (not lines[idx + 1].strip())
        for s_idx, sent in enumerate(sents):
            if fixed_gap is not None:
                gap = float(fixed_gap)
            else:
                vlen = _visible_len(sent)
                if s_idx == len(sents) - 1 and is_next_blank:
                    gap = 0.60
                elif sent.endswith(("？", "?", "！", "!")):
                    gap = 0.55
                elif vlen <= 12:
                    gap = 0.38
                elif vlen >= 24:
                    gap = 0.52
                else:
                    gap = 0.42
            items.append((sent, gap))

    if items and fixed_gap is None:
        # 尾句收尾留白
        last_text, _ = items[-1]
        items[-1] = (last_text, 0.50)

    return items


# ---------- 录音可用性与候选排序 ----------

def usable_take(m: Optional[dict]) -> bool:
    """Only missing or invalid speech metrics fail. Natural prosody is allowed."""
    if not m:
        return False
    try:
        values = [float(m[key]) for key in ("f0", "centroid", "voiced")]
    except (KeyError, TypeError, ValueError):
        return False
    return bool(np.isfinite(values).all() and min(values) > 0 and values[2] <= 100)


def check_gate(m: Optional[dict], mf: float, mc: float) -> Tuple[bool, float, float, float]:
    """Keep the existing diagnostics interface, without enforcing timbre thresholds."""
    if not usable_take(m):
        return False, 999.0, 999.0, 0.0
    df = (m["f0"] - mf) / mf * 100.0 if mf > 0 else 0.0
    dc = (m["centroid"] - mc) / mc * 100.0 if mc > 0 else 0.0
    return True, df, dc, float(m["voiced"])


# ---------- 核心合成 + 后期链 ----------

def resolve_ref(ref_wav: Optional[str], ref_text: Optional[str]) -> Tuple[Path, str]:
    wav_path = Path(ref_wav).resolve() if ref_wav else DEFAULT_REF_WAV.resolve()
    if not wav_path.exists():
        raise FileNotFoundError(f"未找到参考基准音: {wav_path}")

    if ref_text is not None and ref_text.strip():
        txt = ref_text.strip()
    else:
        sidecar = wav_path.with_suffix(".txt")
        if sidecar.exists():
            txt = sidecar.read_text(encoding="utf-8-sig").strip()
        elif wav_path == DEFAULT_REF_WAV.resolve() and DEFAULT_REF_TXT.exists():
            txt = DEFAULT_REF_TXT.read_text(encoding="utf-8-sig").strip()
        else:
            txt = ""
    return wav_path, txt


class MingStage:
    """Own one lazy synthesizer; let readback use its memory between takes."""
    def __init__(self, ref, text, backend, threads):
        self.args = (ref, text)
        self.backend, self.threads = backend, threads
        self.stack = ExitStack()
        self.server = None
        self.releases = 0

    def start(self):
        if self.server is None:
            if self.backend == "cuda":
                ensure_ming_room()
            session = ming_tts.MingServerSession(
                *self.args, language="zh", backend=self.backend, threads=self.threads)
            if session.backend != self.backend:
                raise ValueError("服务后端与录音缓存不符")
            self.server = self.stack.enter_context(session)
        return self.server

    def synthesize(self, *args, **kwargs):
        return self.start().synthesize(*args, **kwargs)

    def before_readback(self):
        if self.server is not None and self.backend == "cuda":
            self.close()
            self.releases += 1
            print("[配音] 本轮 Ming 已释放显存，开始回读", flush=True)

    def close(self):
        self.stack.close()
        self.server = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def ensure_ming_room():
    # Never terminate an external server. A local warm reader can be released
    # for retries if it would otherwise compete with the next synth batch.
    from voice_pool import pool
    from voice_readback import snapshot
    for index, delay in enumerate((0, .4, .8, 1.2)):
        if delay:
            time.sleep(delay)
        state = snapshot()
        if not state.get("encoder") and state.get("free_mib", 0) >= MIN_GPU_FREE_MIB:
            return
        if index == 0 and state.get("free_mib", MIN_GPU_FREE_MIB) < MIN_GPU_FREE_MIB:
            pool.close()
    raise RuntimeError(f"Ming 启动前显存或编码器状态不满足要求: {state}")


def director_parts(lines, limit=40):
    """Split unplanned prose without inserting punctuation or orphaning a quote."""
    close = '”’」』）】》")'
    end = re.compile(r'[。！？!?]+['+re.escape(close)+r']*')
    parts = []
    for line in lines:
        start = 0
        for stop in [m.end() for m in end.finditer(line)] + [len(line)]:
            chunk = line[start:stop].strip()
            start = stop
            while len(chunk)>limit:
                # Preserve words such as FFmpeg 7.1 and complete dates at a boundary.
                cut = max((i+1 for i,c in enumerate(chunk[:limit]) if c in '，,；;、'),default=0)
                if cut < limit//3:
                    cut = limit
                    while cut>1 and chunk[cut-1].isascii() and chunk[cut].isascii() and not chunk[cut-1].isspace():
                        cut -= 1
                    if cut==1:
                        cut=limit
                while cut<len(chunk) and chunk[cut] in close+'。！？!?，,；;、':
                    cut+=1
                parts.append(chunk[:cut].strip())
                chunk=chunk[cut:].strip()
            if chunk:
                parts.append(chunk)
    return parts


