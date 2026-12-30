import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODEL_ROOT=Path(os.environ["VD_HOME"])
BIN_DIR=MODEL_ROOT/"bin"
CACHE_DIR=MODEL_ROOT/"work"
DEFAULT_MODEL=MODEL_ROOT/"ming-3.0-tts-0.5b-q8_0.gguf"
MIN_GPU_FREE_MIB=2500
PARALINGUISTIC_TAGS = (
    "[Breathing]", "[Cough]", "[Sigh]", "[Laughter]", "[Uhm]",
    "[Surprise-ah]", "[Surprise-oh]", "[Dissatisfaction-hnn]",
    "[Confirmation-en]", "[Question-ei]", "[Question-ah]",
    "[Question-en]", "[Question-oh]", "[Question-huh]",
)

_TAG_RE = re.compile(
    "(" + "|".join(re.escape(t) for t in PARALINGUISTIC_TAGS) + ")"
)

_CN_DIGITS = "零一二三四五六七八九"
_CREATIONFLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_CUDA_HW_CACHE: Optional[bool] = None


def _base_env() -> Dict[str, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TMP"] = str(CACHE_DIR)
    env["TEMP"] = str(CACHE_DIR)
    env["PATH"] = str(BIN_DIR) + os.pathsep + env.get("PATH", "")
    return env


def _is_ascii(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _ascii_safe_input(src: Path) -> Path:
    """Windows C++ audio.cpp 无法直接打开含中文的路径，自动映射到纯 ASCII 缓存副本。"""
    src = Path(src).resolve()
    if _is_ascii(str(src)):
        return src
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    st = src.stat()
    tag = hashlib.sha256(f"{src}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    dst = CACHE_DIR / f"ref_{tag}{src.suffix.lower() or '.wav'}"
    if not dst.exists() or dst.stat().st_size != st.st_size:
        shutil.copy2(src, dst)
    return dst


def _gpu_free_mib() -> Optional[int]:
    """查询本机 0 号 GPU 当前空闲显存（MiB），查询失败返回 None。"""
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


def detect_backend(preferred: str = "auto") -> str:
    """探测可用后端：preferred='auto' 时优先 CUDA 且校验空闲显存 >= 2.5GB，否则自动回退 CPU。"""
    global _CUDA_HW_CACHE
    if preferred in ("cpu", "cuda", "vulkan"):
        return preferred

    if _CUDA_HW_CACHE is None:
        cli = BIN_DIR / "audiocpp_cli.exe"
        if not cli.exists():
            raise FileNotFoundError(f"未找到 audiocpp_cli.exe: {cli}")
        p = subprocess.run(
            [str(cli), "--list-devices"],
            cwd=str(BIN_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_base_env(), timeout=180,
            creationflags=_CREATIONFLAGS,
        )
        if p.returncode != 0:
            raise RuntimeError(f"audiocpp_cli --list-devices 失败 (rc={p.returncode}): {(p.stderr or p.stdout or '')[-400:]}")
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        _CUDA_HW_CACHE = bool(re.search(r"(?m)^CUDA:0\b", out))

    if _CUDA_HW_CACHE:
        free_mib = _gpu_free_mib()
        if free_mib is None or free_mib >= MIN_GPU_FREE_MIB:
            return "cuda"
        print(f"[ming-tts] GPU 空闲显存仅 {free_mib} MiB (<{MIN_GPU_FREE_MIB} MiB)，自动回退 0 显存 CPU 防 OOM")
    return "cpu"


def _digits_to_cn_literal(s: str) -> str:
    return "".join(_CN_DIGITS[int(c)] for c in s)


def _digits_to_cn_yao(s: str) -> str:
    return _digits_to_cn_literal(s).replace("一", "幺")


def _int_to_cn(n: int) -> str:
    """将非负整数转换为自然中文口语读法（支持到亿级）。"""
    if n < 0:
        return "负" + _int_to_cn(-n)
    if n < 10:
        return _CN_DIGITS[n]
    if n < 20:
        return "十" + ("" if n == 10 else _CN_DIGITS[n % 10])

    def _under_10000(v: int) -> str:
        units = ["", "十", "百", "千"]
        res = []
        zero_pending = False
        s = str(v)
        length = len(s)
        for i, ch in enumerate(s):
            d = int(ch)
            pos = length - 1 - i
            if d == 0:
                zero_pending = True
            else:
                if zero_pending and res:
                    res.append("零")
                zero_pending = False
                if d == 1 and pos == 1 and not res:
                    res.append("十")
                else:
                    res.append(_CN_DIGITS[d] + units[pos])
        return "".join(res)

    if n < 10000:
        return _under_10000(n)
    if n < 100000000:
        hi, lo = divmod(n, 10000)
        head = _under_10000(hi) + "万"
        if lo == 0:
            return head
        sep = "零" if lo < 1000 else ""
        return head + sep + ("一" if 10 <= lo < 20 else "") + _under_10000(lo)
    hi, lo = divmod(n, 100000000)
    head = _int_to_cn(hi) + "亿"
    if lo == 0:
        return head
    sep = "零" if lo < 10000000 else ""
    return head + sep + ("一" if 10 <= lo < 20 else "") + _int_to_cn(lo)


def _num_str_to_cn(s: str) -> str:
    if "." in s:
        a, b = s.split(".", 1)
        return f"{_int_to_cn(int(a))}点{_digits_to_cn_literal(b)}"
    return _int_to_cn(int(s))


def _idx_to_alpha(idx: int) -> str:
    """将非负整数编码为纯大写字母串，避免被数字归一化正则误伤。"""
    chars: List[str] = []
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(65 + rem))
    return "".join(reversed(chars))


def _file_sha256_prefix(p: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _wav_duration_or_none(p: Path) -> Optional[float]:
    if not p.exists() or p.stat().st_size < 1000:
        return None
    try:
        with wave.open(str(p), "rb") as w:
            nframes, sr = w.getnframes(), w.getframerate()
            if nframes <= 0 or sr <= 0:
                return None
            return round(nframes / float(sr), 3)
    except Exception:
        return None


def normalize_zh_text(text: str) -> str:
    """将口播文本中的数字、年份、百分比、小数等转为中文口语，同时保护副语言标签。"""
    tags: List[str] = []

    def _hold(m: re.Match) -> str:
        idx = len(tags)
        tags.append(m.group(0))
        return f"\x00MINGTAG{_idx_to_alpha(idx)}\x00"

    # Read by context before generic ranges/decimals. Code and addresses are literal.
    s = _TAG_RE.sub(_hold, text)
    s = re.sub(r"https?://[^\s，。！？；]+|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9_.-]+|"
               r"\x60[^\x60]+\x60|[A-Za-z]:[\\/][^\s，。！？；]+", _hold, s)
    s = re.sub(r"[\x60*_#]", "", s).translate(str.maketrans(
        "０１２３４５６７８９％＋－．", "0123456789%+-."))
    # Keep the original displayed text separate from the spoken form.
    s = re.sub(r"(?<![\d.])((?:19|20)\d\d)[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\d|3[01])(?![\d.])",
               lambda m: _digits_to_cn_literal(m[1])+"年"+_int_to_cn(int(m[2]))+"月"+_int_to_cn(int(m[3]))+"日", s)
    s = re.sub(r"(?<![\d.])((?:19|20)\d{2})[^\S\r\n]*(?=年|最新版|版|款)",
               lambda m: _digits_to_cn_literal(m[1]), s)
    s = re.sub(r"(?<!\d)0(\d)(?=月|日|号)", r"\1", s)
    s = re.sub(r"(?<=\d)\s+(?=Astra(?![a-zA-Z]))","，",s,flags=re.I)
    # Durations and clock times share a colon. Scope durations to explicit cues.
    def elapsed(m):
        parts = [int(x) for x in re.split("[:：]",m[2])]
        units = ["小时","分","秒"][-len(parts):]
        return m[1]+("".join(_int_to_cn(n)+u for n,u in zip(parts,units) if n) or "零秒")
    s = re.sub(r"((?:倒计时|时长|进度|耗时|时间码|播放到|跳到|用时|视频前|片头前|前奏|片长|开头前)[为是约：: ]*)(\d{1,3}(?:[:：][0-5]\d){1,2})(?![\d:：])",elapsed,s)
    # Common video aspect ratios. Explicit clock cues take priority.
    s = re.sub(r"((?:配比|压缩比|比例|宽高比|画幅|分辨率|屏幕比)[是为约：: ]*)(\d+)\s*[:：]\s*(\d+)",
               r"\1\2比\3",s)
    def ratio(m):
        if re.search(r"(?:上午|下午|晚上|时间|早上|中午|凌晨|今天|明天|今晚|时间是|会议|开会|定在|每天)\s*$",s[:m.start()]):
            return m[0]
        if re.match(r"\s*(?:开始|开会|结束|出发|到达|发车|起飞|发布)",s[m.end():]):
            return m[0]
        return m[0].replace("：","比").replace(":","比")
    s = re.sub(r"(?<![\d:：])(?:16[:：]9|9[:：]16|4[:：]3|3[:：]4|1[:：]1|21[:：]9)(?![\d:：])",ratio,s)
    def clock(m):
        h, minute, sec = m.groups()
        return (_int_to_cn(int(h))+"点"+(("零" if minute[0]=="0" else "")+_int_to_cn(int(minute))+"分" if int(minute) else ("零分" if sec else "整"))+
                (_int_to_cn(int(sec))+"秒" if sec else ""))
    s = re.sub(r"(?<![\d:])([01]?\d|2[0-3])[:：]([0-5]\d)(?:[:：]([0-5]\d))?(?![\d:])", clock, s)
    def literal(m):
        return _digits_to_cn_literal(m[0])
    # Only infer a bare code for a whole utterance. Keep years and GPU models literal.
    bare = s.strip()
    if re.fullmatch(r"\d{4,6}", bare):
        if re.fullmatch(r"(?:19|20)\d{2}|[1-5]0[5-9]0|16[56]0", bare):
            return _digits_to_cn_literal(bare)
        return _digits_to_cn_yao(bare)
    s = re.sub(r"(?<![\d.])(?:126|163|189)(?=\s*(?:邮箱|邮件))",
               lambda m: _digits_to_cn_yao(m[0]),s)
    s = re.sub(r"((?:验证码|校验码|取件码|尾号|编号|邮编|端口号?)[:： ]*(?:是|为)?[:： ]*)(\d+)(?!\d|\.\d)",
               lambda m:m[1]+_digits_to_cn_yao(m[2]),s)
    s = re.sub(r"(?<![\d.])\d{4,6}(?=\s*(?:是|为)?\s*(?:登录)?验证码)",
               lambda m: _digits_to_cn_yao(m[0]),s)
    s = re.sub(r"(?<!\d)\+86(?=1[3-9]\d{9}(?!\d))","加八六 ",s)
    s = re.sub(r"(?<!\d)\+(86|852|886|1)(?!\d)",lambda m:"加"+_digits_to_cn_literal(m[1]),s)
    s = re.sub(r"(?<![\d.$€¥￥])(1[3-9]\d)[ -]?(\d{4})[ -]?(\d{4})(?!\d|\.\d|\s*(?:元|美元|港币|欧元|个|次|人|条|字|枚|台|万|亿|%))",
               lambda m:_digits_to_cn_yao(''.join(m.groups())),s)
    # Pronounce Ti as 钛 only in GeForce names; leave source captions untouched.
    s = re.sub(r"\b([RG]\s*T\s*X)[ -]*(\d{3,4})(?!\d)(?:[ -]*(Ti)(?!\w))?",
               lambda m:" ".join(m[1].replace(" ","").upper())+" "+_digits_to_cn_literal(m[2])+("钛" if m[3] else ""),
               s,flags=re.ASCII|re.I)
    s = re.sub(r"(?<![\w.])([1-5]0[5-9]0|16[56]0|[5679][5-9]0)[ -]*Ti(?!\w)",
               lambda m:_digits_to_cn_literal(m[1])+"钛",s,flags=re.ASCII|re.I)
    s = re.sub(r"(?<!\d)(\d{3,4})[x×X](\d{3,4})(?!\d)",lambda m:
               _int_to_cn(int(m[1]))+"乘"+_int_to_cn(int(m[2])),s)
    s = re.sub(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)", lambda m:m[0].replace(",",""),s)
    s = re.sub(r"(?<![A-Za-z0-9])[Hh]\.?(26[45])(?!\d)",lambda m:"H "+_digits_to_cn_literal(m[1]),s)
    s = re.sub(r"(?<![a-zA-Z])[vV](?=\d+\.)","版本",s)
    s = re.sub(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
               lambda m:"点".join(_digits_to_cn_literal(x) for x in m[0].split(".")),s)
    def financial(m):
        from decimal import Decimal
        scale = {"K": 1000,"M": 1000000,"B":1000000000,"T":1000000000000}[m[3].upper()]
        amount = format(Decimal(m[2])*scale,"f")
        if "." in amount:
            amount=amount.rstrip("0").rstrip(".")
        return m[1]+amount
    s = re.sub(r"(US\$|HK\$|[$€¥￥])\s*(\d+(?:\.\d+)?)\s*([kKmMbBtT])(?![A-Za-z])",financial,s)
    s = re.sub(r"(?<=\d)(?=[A-Za-z])"," ",s)
    s = re.sub(r"(?i)(?<=\d) (KB|MB|GB|TB|FPS)(?![a-zA-Z])",lambda m:" "+" ".join(m[1].upper()),s)
    s = re.sub(r"(?<![\d.])(?:\d+\.){2,}\d+(?!\d)",lambda m:
               "点".join(_num_str_to_cn(x) if not x.startswith("0") else _digits_to_cn_literal(x)
                         for x in m[0].split(".")),s)
    s = re.sub(r"(?<![a-zA-Z])((?:Chat\s*)?G\s*P\s*T|Claude|Gemini|DeepSeek|GLM)-(?=\d)",r"\1 ",s,flags=re.I)

    s = re.sub(r"(?<![$€¥￥\d.])\d{7,12}(?=\s*(?:元|美元|港币|个|次|人|条|字|枚|台))",
               lambda m:_int_to_cn(int(m[0])) if m[0][0]!='0' else literal(m),s)
    s = re.sub(r"-(?=\d)",lambda m: "-" if re.search(r"[\d%.A-Za-z]\s*$",s[:m.start()]) else "负",s)
    def cash(m):
        amount, unit = m[2], {"$":"美元","¥":"元","￥":"元","€":"欧元","HK$":"港币","US$":"美元"}[m[1]]
        suffix = s[m.end():].lstrip()
        return _num_str_to_cn(amount)+m[3]+("" if suffix.startswith(unit) else unit)
    s = re.sub(r"(HK\$|US\$|[$¥￥€])\s*(\d+(?:\.\d+)?)(万亿|[万亿]?)",cash,s)
    s = re.sub(r"(?<!\d)(\d+(?:\.\d+)?)\s*%?\s*[-~～—–]\s*(\d+(?:\.\d+)?)\s*%",
               lambda m:"百分之"+_num_str_to_cn(m[1])+"到百分之"+_num_str_to_cn(m[2]),s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%",lambda m:"百分之"+_num_str_to_cn(m[1]),s)
    # 5. 数字区间：3-5秒 / 8~10秒
    s = re.sub(
        r"(\d+(?:\.\d+)?)\s*[-~～—–]\s*(\d+(?:\.\d+)?)",
        lambda m: f"{_num_str_to_cn(m.group(1))}到{_num_str_to_cn(m.group(2))}",
        s,
    )
    # 6. 小数：1.5 / 0.5
    s = re.sub(
        r"(?<!\d)(\d+)\.(\d+)(?!\d)",
        lambda m: f"{_int_to_cn(int(m.group(1)))}点{_digits_to_cn_literal(m.group(2))}",
        s,
    )
    # 7. 整数（长于 6 位如手机号/编号按位读，其余按中文数值读）
    def _rep_int(m: re.Match) -> str:
        raw = m.group(0)
        if len(raw) > 6 or (len(raw) > 1 and raw.startswith("0")):
            return _digits_to_cn_literal(raw)
        return _int_to_cn(int(raw))

    s = re.sub(r"(?<!\d)\d+(?!\d)", _rep_int, s)

    s = re.sub(r"(美元|港币|欧元|元)\s*/\s*(月|年|天|次|小时)",r"\1每\2",s)
    # 8. 标点轻清理与空白折叠
    s = re.sub(r"\s+", " ", s).strip()

    # 还原副语言标签
    for idx, tag in enumerate(tags):
        s = s.replace(f"\x00MINGTAG{_idx_to_alpha(idx)}\x00", tag)
    return s


def _visible_len(text: str) -> int:
    """估算语音字符长度（排除副语言标签本身）。"""
    return len(_TAG_RE.sub("", text).strip())


def _hard_split_clause(clause: str, max_chars: int) -> List[str]:
    """对不含逗号的超长子句按 max_chars 硬切（不切碎副语言标签）。"""
    tokens = _TAG_RE.split(clause)
    chunks: List[str] = []
    cur = ""
    cur_len = 0
    for tok in tokens:
        if not tok:
            continue
        if _TAG_RE.fullmatch(tok):
            cur += tok
            continue
        for ch in tok:
            if cur_len >= max_chars:
                chunks.append(cur.strip())
                cur = ch
                cur_len = 1
            else:
                cur += ch
                cur_len += 1
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def safe_split_long_sentence(text: str, max_chars: int = 40) -> str:
    """长句安全防漂断句：确保任意两个句末标点间 <= max_chars，避免 Ming-3.0 超过 8-9 秒后半段发虚。"""
    parts = re.split(r"([。！？!?])", text)
    sentences: List[str] = []
    buf = ""
    for p in parts:
        if p in ("。", "！", "？", "!", "?"):
            buf += p
            sentences.append(buf.strip())
            buf = ""
        else:
            buf += p
    if buf.strip():
        sentences.append(buf.strip())

    out: List[str] = []
    for sent in sentences:
        if not sent:
            continue
        if _visible_len(sent) <= max_chars:
            out.append(sent)
            continue
        # 按逗号/分号切子句，再贪心拼成 <= max_chars 的短句，用句号隔开触发 Ming 安全切块
        sub_parts = re.split(r"([，；,;：:])", sent)
        clauses: List[str] = []
        cb = ""
        for sp in sub_parts:
            if sp in ("，", "；", ",", ";", "：", ":"):
                cb += sp
                clauses.append(cb)
                cb = ""
            else:
                cb += sp
        if cb:
            clauses.append(cb)

        cur = ""
        for cl in clauses:
            if _visible_len(cl) > max_chars:
                if cur.strip():
                    out.append(re.sub(r"[，；,;：:]+$", "。", cur.strip()))
                    cur = ""
                hard_pieces = _hard_split_clause(cl, max_chars)
                for hp in hard_pieces[:-1]:
                    out.append(re.sub(r"[，；,;：:]+$", "", hp) + "。")
                cur = hard_pieces[-1]
            elif cur and _visible_len(cur + cl) > max_chars:
                out.append(re.sub(r"[，；,;：:]+$", "。", cur.strip()))
                cur = cl
            else:
                cur += cl
        if cur.strip():
            out.append(cur.strip())

    return "".join(out)


def prepare_text(text: str, normalize: bool = True, max_chunk_chars: int = 40) -> str:
    s = normalize_zh_text(text) if normalize else text.strip()
    if max_chunk_chars > 0:
        s = safe_split_long_sentence(s, max_chars=max_chunk_chars)
    return s


def synthesize_cli(
    text: str,
    out_wav: Path,
    ref_wav: Path,
    ref_text: str,
    *,
    language: str = "zh",
    backend: str = "auto",
    threads: int = 10,
    seed: int = 1895,
    model: Path = DEFAULT_MODEL,
    normalize: bool = True,
    max_chunk_chars: int = 40,
) -> float:
    """单句 CLI 合成（无需起 HTTP 服务），返回音频时长（秒）。"""
    actual_backend = detect_backend(backend)
    final_text = prepare_text(text, normalize=normalize, max_chunk_chars=max_chunk_chars)
    out_wav = Path(out_wav).resolve()
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    safe_ref = _ascii_safe_input(ref_wav)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target_out = CACHE_DIR / f"out_{uuid.uuid4().hex[:12]}.wav"

    cmd = [
        str(BIN_DIR / "audiocpp_cli.exe"),
        "--family", "ming3_tts",
        "--task", "clon",
        "--backend", actual_backend,
        "--threads", str(threads),
        "--model", str(model),
        "--voice-ref", str(safe_ref),
        "--request-option", f"language={language}",
        "--request-option", f"seed={seed}",
        "--text", final_text,
        "--out", str(target_out),
    ]
    if ref_text:
        cmd += ["--request-option", f"reference_text={ref_text}"]

    try:
        p = subprocess.run(
            cmd,
            cwd=str(BIN_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_base_env(), timeout=180,
            creationflags=_CREATIONFLAGS,
        )
        dur = _wav_duration_or_none(target_out)
        if p.returncode != 0 or dur is None:
            msg = (p.stderr or p.stdout or "")[-800:]
            raise RuntimeError(f"Ming TTS 合成失败 (rc={p.returncode}): {msg}")
        shutil.move(str(target_out), str(out_wav))
        return dur
    finally:
        if target_out.exists():
            try:
                target_out.unlink()
            except OSError:
                pass


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class MingServerSession:
    """批量合成热加载会话：一次加载模型 + 缓存参考音频，结束自动关停零残留。"""

    def __init__(
        self,
        ref_wav: Path,
        ref_text: str,
        *,
        language: str = "zh",
        backend: str = "auto",
        threads: int = 10,
        model: Path = DEFAULT_MODEL,
    ):
        self.ref_wav = Path(ref_wav).resolve()
        self.ref_text = ref_text.strip()
        self.language = language
        self.backend = detect_backend(backend)
        self.threads = threads
        self.model = Path(model).resolve()
        self.port = _pick_free_port()
        self.proc: Optional[subprocess.Popen] = None
        self._stderr_fh = None
        self._stderr_path: Optional[Path] = None
        self.model_id = "ming3-tts-0.5b"

    def _read_stderr_tail(self) -> str:
        if self._stderr_path and self._stderr_path.exists():
            try:
                return self._stderr_path.read_text(encoding="utf-8", errors="replace")[-600:]
            except OSError:
                return ""
        return ""

    def __enter__(self) -> "MingServerSession":
        safe_ref = _ascii_safe_input(self.ref_wav)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._stderr_path = CACHE_DIR / f"server_{self.port}_{uuid.uuid4().hex[:8]}.log"
        cmd = [
            str(BIN_DIR / "audiocpp_server.exe"),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--no-ui",
            "--backend", self.backend,
            "--threads", str(self.threads),
            "--model", str(self.model),
            "--family", "ming3_tts",
            "--model-id", self.model_id,
            "--task", "clon",
            "--voice-ref", str(safe_ref),
            "--session-option", "ming3_tts.reference_cache=true",
            "--request-option", f"language={self.language}",
        ]
        if self.ref_text:
            cmd += ["--reference-text", self.ref_text]

        try:
            self._stderr_fh = open(self._stderr_path, "wb")
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(BIN_DIR),
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fh,
                env=_base_env(),
                creationflags=_CREATIONFLAGS,
            )
            base_url = f"http://127.0.0.1:{self.port}"
            deadline = time.time() + 60.0
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"audiocpp_server 提前退出 (rc={self.proc.returncode}): {self._read_stderr_tail()}"
                    )
                try:
                    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=1.5) as r:
                        if r.status == 200:
                            return self
                except Exception:
                    time.sleep(0.3)
            raise RuntimeError(f"audiocpp_server 启动超时 (60s): {self._read_stderr_tail()}")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        *,
        seed: int = 1895,
        normalize: bool = True,
        max_chunk_chars: int = 40,
    ) -> float:
        final_text = prepare_text(text, normalize=normalize, max_chunk_chars=max_chunk_chars)
        out_wav = Path(out_wav).resolve()
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model_id,
            "input": final_text,
            "response_format": "wav",
            "language": self.language,
            "options": {
                "language": self.language,
                "seed": seed,
            },
        }
        if self.ref_text:
            payload["options"]["reference_text"] = self.ref_text

        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/audio/speech",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"Ming server HTTP {e.code}: {detail[:500]}") from e

        if len(data) < 1000 or not data.startswith(b"RIFF"):
            raise RuntimeError(f"Ming server 返回异常音频数据 (len={len(data)})")
        tmp_out = out_wav.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp_out.write_bytes(data)
            dur = _wav_duration_or_none(tmp_out)
            if dur is None:
                raise RuntimeError("Ming server 返回音频无法解析为合法 WAV")
            os.replace(tmp_out, out_wav)
            return dur
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3)
            finally:
                self.proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None
        if self._stderr_path and self._stderr_path.exists():
            try:
                self._stderr_path.unlink()
            except OSError:
                pass
            self._stderr_path = None


