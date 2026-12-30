"""Offline second opinion for the personal Ming voice. No transcript prompt.

Model: robinsonphan/sensevoice-small-zh-pinyin-dual-ctc @ ea81ad8 (INT8).
CMVN: FunAudioLLM/SenseVoiceSmall @ e8033a3. Files are local, not redistributed.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


ROOT = Path(__import__("os").environ["VD_HOME"])/"phones"
FILES = {
    "sensevoice_dual_int8.onnx": "ed3c7db2468b99fd3811578fff6000c990875c22b1e93abcd08f9c05bc61a93a",
    "vocab_pinyin.json": "8f9060fab8b31dec4920132d9d2aebde3fa77b4d6ff815ef2d1e59cf4b3d2ddf",
    "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
}
# Only these contexts have paired positive and negative personal recordings.
# In particular, never retry 行 based on the recognizer's preference for xing2.
PAIRS = {("调","diào"): ("diao4","tiao2"), ("还","hái"): ("hai2","huan2")}


@lru_cache(maxsize=1)
def load():
    import onnxruntime as ort
    for name, expected in FILES.items():
        with (ROOT/name).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                raise ValueError(f"unexpected phonetic model file {name}")
    vocab=json.loads((ROOT/"vocab_pinyin.json").read_bytes())
    shift,scale=[np.fromstring(line.split("[")[1].split("]")[0],sep=" ")
                 for line in (ROOT/"am.mvn").read_text("utf8").splitlines()
                 if line.startswith("<LearnRateCoef>")]
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    opts.add_session_config_entry("session.disable_prepacking","1")
    session=ort.InferenceSession(str(ROOT/"sensevoice_dual_int8.onnx"),opts,
                                 providers=["CPUExecutionProvider"])
    return session,vocab,shift,scale


def features(y):
    # 16k mono, 25 ms Hamming, 10 ms shift, 80 Mel bands, 7 frames every 60 ms.
    frames=np.lib.stride_tricks.sliding_window_view(y*32768.,400)[::160]
    frames=frames-frames.mean(1,keepdims=True)
    z=frames-.97*np.pad(frames,((0,0),(1,0)),mode="edge")[:,:-1]
    power=abs(np.fft.rfft(z*np.hamming(400),512))[:,:256]**2
    mel=1127*np.log1p(np.arange(256)*16000/512/700.)
    grid=np.linspace(1127*np.log1p(20/700.),1127*np.log1p(8000/700.),82)
    filters=np.maximum(0,1-abs(mel[:,None]-grid[1:-1])/(grid[1]-grid[0]))
    bank=np.log(np.maximum(np.finfo(np.float32).eps,power@filters))
    pad=np.pad(bank,((3,3),(0,0)),mode="edge")
    return np.hstack([pad[i:i+len(bank):6] for i in range(7)])


def predict(y,sr):
    session,vocab,shift,scale=load()
    x=((features(resample_poly(y,16000,sr))+shift)*scale).astype("float32")[None]
    data=session.run(["pinyin_log_probs"],{"feats":x,"feats_lens":np.array([x.shape[1]],np.int32)})[0]
    return {s:data[:,0,vocab[s]] for pair in PAIRS.values() for s in pair}


def scores(data,pair,a,b):
    points=np.arange(len(data[pair[0]]))*.06
    mask=(points>a-.12)&(points<b+.12)
    if not mask.any():
        raise ValueError("phonetic window outside audio")
    return [round(float(data[s][mask].max()),3) for s in pair]


def decision(full,local):
    # Peaks are acoustic hints, not calibrated probabilities. A weak winner
    # (including a near-blank frame) must not authorize a replacement.
    if not np.isfinite(full).all():
        return "uncertain"
    good,alt=full
    if good>=-2 and good-alt>=2:
        return "supports"
    if alt<=good:
        return "uncertain"
    if local and np.isfinite(local).all() and alt>=-1 and local[1]>=-1 and local[1]-local[0]>=2 and alt-good>=.5:
        return "retry"
    return "listen"


def locate(row,hit):
    # Resolve repeated occurrences using the original order, never fuzzy search
    # through neighboring syllables. Reject non-unique/merged ASR alignments.
    chars={hit["char"],hit["hint"]}
    delivery=row.get("delivery",row["text"])
    pos=[i for i,c in enumerate(delivery) if c in chars]
    stamps=[(a,b) for t,a,b in row["asr"]["words"] if t in chars]
    if len(pos)==len(stamps) and hit["index"] in pos:
        a,b=stamps[pos.index(hit["index"])]
        if 0<=a<b and b-a<=.55:
            return a,b


def eligible(row):
    return any((h["char"],h["reading"]) in PAIRS and h["hint"]!=h["char"]
               for h in row.get("polyphones",[]))


def check(row):
    items=[]
    wave=full=None
    for h in row.get("polyphones",[]):
        pair=PAIRS.get((h["char"],h["reading"]))
        if not pair or h["hint"]==h["char"]:
            continue
        item=dict(index=h["index"],phrase=h["phrase"],pair=pair,result="uncertain")
        items.append(item)
        at=locate(row,h)
        if not at:
            continue
        if wave is None:
            wave,sr=sf.read(row["processed"])
            full=predict(wave,sr)
        a,b=at
        if b>len(wave)/sr+.02:
            continue
        whole=scores(full,pair,a,b)
        local=None
        if whole[1]>whole[0]:
            start=max(0,a-.42)
            end=min(len(wave)/sr,b+.42)
            if end-start<len(wave)/sr-.1:
                sub=predict(wave[round(sr*start):round(sr*end)],sr)
                local=scores(sub,pair,a-start,b-start)
        item.update(full=whole,local=local,result=decision(whole,local))
    return items
