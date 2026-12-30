"""Portable voice/timing interchange. Seconds on a single audio clock, never frames."""
import hashlib
import json
import math
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_bytes().decode("utf-8-sig"))


def write(path, doc):
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2)+"\n", "utf8")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@contextmanager
def fresh(out):
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"已有版本，另选输出目录 {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".stage-") as staging:
        package=Path(staging)/"pack"
        package.mkdir()
        yield package
        package.rename(out)


def ms(t):
    return round(t*1000)


def stamp(t):
    minutes,r=divmod(ms(t),60000)
    s,sub=divmod(r,1000)
    return f"{minutes//60:02d}:{minutes%60:02d}:{s:02d},{sub:03d}"


def width(s):
    return sum(.53 if c.isascii() else 1 for c in s)


def phrases(line,limit=17):
    """Prefer natural pauses. Do not invent character times inside an ASR token."""
    text=line["text"]
    cap=line.get("cap",[])
    start,end=line["start"],line["end"]
    if not cap or width(text)<=limit:
        return [(start,end,text)]
    cuts=[(0,start)]
    for i,(a,b) in enumerate(zip(cap,cap[1:]),1):
        if b["s"]<a["e"] or b["s"]>=b["e"] or not b["c"].isalnum():
            continue
        if re.search(r"[a-zA-Z0-9./:]",a["c"]) and b["c"].isascii():
            continue
        if b["s"]>cuts[-1][1] and b["s"]<end:
            cuts.append((i,b["s"]))
    cuts.append((len(text),end))
    best=[(0,[])]
    for j,(right,t1) in enumerate(cuts[1:],1):
        options=[]
        for k,(left,t0) in enumerate(cuts[:j]):
            chunk=text[left:right]
            w=width(chunk)
            cost=3+max(0,w-limit)**2*8+max(0,4-w)**2+max(0,1.02-(t1-t0))**2*100
            if left and text[:left].rstrip()[-1:] not in "，。！？、；：,;!?" :
                cost+=10
            options.append((best[k][0]+cost,best[k][1]+[(t0,t1,chunk)]))
        best.append(min(options,key=lambda x:x[0]))
    return best[-1][1]


def srt(lines):
    cues=[piece for line in lines for piece in phrases(line)]
    return "".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n\n"
                   for i,(a,b,t) in enumerate(cues,1))


def check_timing(track,script):
    duration=track["duration"]
    require(type(duration) in (float,int) and math.isfinite(duration) and duration>0,"无效时长")
    rows=track["timeline"]
    if track["mode"]=="silent":
        require(not rows and not script and not track["review"],"静音包不能假冒口播")
        return
    require(track["mode"]=="speech" and rows,"口播缺少真实时间轴")
    require("".join(r["text"] for r in rows)=="".join(
        s.strip() for s in script.splitlines() if s.strip()),"稿件与时间轴不一致")
    cursor=0
    for n,r in enumerate(rows,1):
        a,b=r["start"],r["end"]
        require(r["i"]==n and cursor<=a<b<=duration and ms(a)<ms(b)
                and abs((b-a)-r["dur"])<.0011,f"第 {n} 句时间或顺序异常")
        text=r["text"]
        require(text.strip() and not re.search(r"[\r\n]",text),f"第 {n} 句原文为空或含换行")
        cursor=b
        chars=r.get("cap",[])
        if not chars:
            continue
        require("".join(c["c"] for c in chars)==text,f"第 {n} 句逐字内容不一致")
        prev=a
        for c in chars:
            require(len(c["c"])==1 and prev<=c["s"]<=c["e"]<=b,f"第 {n} 句逐字时间异常")
            prev=c["s"]
    require(all(type(x["i"]) is int and 1<=x["i"]<=len(rows) for x in track["review"]),"复听句号越界")
    if track["source"]=="provided":
        require({x["i"] for x in track["review"] if x["hold"]}==set(range(1,len(rows)+1)),
                "旧版外部轨道缺少逐句复听状态，需重新导入")


def cue(track,i,word,occurrence=None):
    require(type(i) is int and 1<=i<=len(track["timeline"]) and word,"缺少句号或锚词")
    row=track["timeline"][i-1]
    offsets=[m.start() for m in re.finditer(re.escape(word),row["text"])]
    require(len(offsets)==1 or occurrence is not None,f"第 {i} 句没有唯一的「{word}」")
    k=1 if occurrence is None else occurrence
    require(1<=k<=len(offsets),f"第 {i} 句未找到该次「{word}」")
    j=offsets[k-1]
    chars=row.get("cap",[])[j:j+len(word)]
    require(chars and chars[0]["s"]<chars[0]["e"],f"「{word}」无可靠起点，请改用词组或实听定点")
    require(not j or row["cap"][j-1]["e"]<=chars[0]["s"] or not row["cap"][j-1]["c"].isalnum(),
            f"「{word}」在共享时间的词组内部")
    return chars[0]["s"]


def review_reel(folder,track):
    """One excerpt per flagged line, preserving the original audio speed."""
    if not track["review"]:
        return
    pieces,labels=[],[]
    total=0
    with sf.SoundFile(folder/"voice.wav") as f:
        sr=f.samplerate
        for item in track["review"]:
            r=track["timeline"][item["i"]-1]
            start=max(0,round((r["start"]-.1)*sr))
            f.seek(start)
            audio=f.read(round((r["end"]+.12)*sr)-start,always_2d=True)
            stop=total+len(audio)
            labels.append((total/sr,stop/sr,f"{item['i']} · {item['reason']}  {r['text']}"))
            space=np.zeros((round(sr*.3),f.channels))
            pieces.extend([audio,space])
            total=stop+len(space)
    sf.write(folder/"review.wav",np.concatenate(pieces[:-1]),sr,subtype="PCM_16")
    (folder/"review.srt").write_text("".join(
        f"{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n\n" for i,(a,b,t) in enumerate(labels,1)),"utf8")


def seal(folder,track,script="",wav=None):
    check_timing(track,script)
    if wav:
        shutil.copyfile(wav,folder/"voice.wav")
        require(sha(folder/"voice.wav")==track["audio_sha256"],"WAV 与原时间轴指纹不符")
        (folder/"script.txt").write_text(script,"utf8")
        (folder/"voice.srt").write_text(srt(track["timeline"]),"utf8")
        review_reel(folder,track)
    write(folder/"track.json",track)
    write(folder/"files.json",{f.name:sha(f) for f in sorted(folder.iterdir())})
    return verify(folder)


def verify(folder):
    folder=Path(folder)
    index=read(folder/"files.json")
    require(index and "track.json" in index,"缺少交接清单")
    for name,digest in index.items():
        require(Path(name).name==name and sha(folder/name)==digest,f"{name} 内容已变化")
    track=read(folder/"track.json")
    require(track["schema"]=="track/1","未知时间轴格式")
    if track["mode"]=="speech":
        require({"voice.wav","script.txt","voice.srt"}<=index.keys(),"音轨包缺件")
        require(index["voice.wav"]==track["audio_sha256"],"错版音轨")
        if track["review"]:
            require({"review.wav","review.srt"}<=index.keys(),"待听片段缺失")
        info=sf.info(folder/"voice.wav")
        require(info.format in ("WAV","WAVEX") and abs(info.duration-track["duration"])<.002,
                "WAV 实音时长不符")
        script=(folder/"script.txt").read_text("utf8")
        check_timing(track,script)
        require((folder/"voice.srt").read_text("utf8")==srt(track["timeline"]),"字幕和时间轴不一致")
    else:
        check_timing(track,"")
    return track


def listen(folder,receipt,heard):
    track=verify(folder)
    require(heard and set(heard)<={x["i"] for x in track["review"]},"仅能登记待听清单中的句号")
    with Path(receipt).open("x",encoding="utf8") as f:
        json.dump(dict(pack=sha(folder/"files.json"),heard=sorted(set(heard))),f,indent=2)


def ready(folder,track,receipt=None):
    heard=set()
    if receipt:
        r=read(receipt)
        require(r["pack"]==sha(folder/"files.json"),"试听记录属于另一版声音或字幕")
        heard=set(r["heard"])
    pending=[x["i"] for x in track["review"] if x["hold"] and x["i"] not in heard]
    require(not pending,f"请先复听 review.wav 中的原稿句号 {pending}")
