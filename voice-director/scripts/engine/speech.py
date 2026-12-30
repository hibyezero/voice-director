"""Input adapters. Local take/cache paths never enter the portable package."""
from difflib import SequenceMatcher
from pathlib import Path
import sys
import subprocess
import time

import soundfile as sf
from tracks import read,write,sha,require,seal,fresh

TOOLS=Path(__file__).resolve().parents[1]


def timed(n,item):
    text=item["text"]
    start,end=item["start"],item["end"]
    row=dict(i=n,text=text,start=start,end=end,dur=round(end-start,6))
    if item.get("cap"):
        row["cap"]=[{k:c[k] for k in ("c","s","e")} for c in item["cap"]]
    return row


def script_text(src):
    return Path(src).read_text("utf-8-sig")


def import_directed(script,wav,report):
    d=read(report)
    root=Path(d["cut"])
    tl=read(root/"timeline.json")
    local=read(root/"report.json")
    checksum=sha(wav)
    require(checksum==sha(root/"sample.wav"),"选中的音轨与实音时间轴来源不同")
    require(d["stats"]==local["stats"] and d["status"]==local["status"] and
            d.get("phones_listen",[])==local.get("phones_listen",[]),"检测状态与配音原记录不一致")
    require(d["status"] in ("flagged","listen") and
            bool(d["stats"]["review"])==(d["status"]=="flagged"),"审核状态无法解释")
    require(len(tl["lines"])==d["lines"] and abs(tl["total"]-d["stats"]["duration_sec"])<.002,
            "配音报告与时间轴版本不符")
    rows=[]
    pending=[]
    ids=set()
    for n,(t,meta) in enumerate(zip(tl["lines"],d["timeline"],strict=True),1):
        require(t["real"] and t["show"]==meta["text"]==d["records"][str(n)]["text"]
                and t["start"]==meta["start"] and abs(t["end"]-t["start"]-meta["dur"])<.001,
                f"第 {n} 句为估时或与实音不一致")
        require(meta["i"] not in ids,"重复原句号")
        ids.add(meta["i"])
        rows.append(timed(n,dict(t,text=t["show"])))
        reasons=[]
        stats=d["stats"]
        for label,field in (("数字读法","digit_review"),("多音字冲突","phones_review"),("音色","voice_review")):
            if n in stats.get(field,[]): reasons.append(label)
        if n in d.get("phones_listen",[]) and "多音字冲突" not in reasons:
            reasons.append("多音字复听")
        hold=n in stats["review"]
        if reasons or hold:
            pending.append(dict(i=n,reason="、".join(reasons) or "听检",hold=hold))
    require(set(stats["review"])=={e["i"] for e in pending if e["hold"]},"复听清单不完整")
    return dict(schema="track/1",mode="speech",source="directed",duration=tl["total"],
                audio_sha256=checksum,timeline=rows,review=pending),script_text(script)


def external(script,wav,timing):
    d=read(timing)
    require(sha(wav)==d["audio_sha256"],"外部时间轴未绑定这条音轨")
    require(d.get("mode","speech")=="speech","外部输入需为有声轨道")
    require(d.get("status")!="flagged" or d.get("review"),"外部报告缺少待听句号")
    rows=[timed(i,r) for i,r in enumerate(d["timeline"],1)]
    # A supplied fingerprint binds the file, not the timing of the words.
    # Carry every sentence through the listening step on first import.
    pending=[dict(i=r["i"],hold=True,reason="外部音轨核听") for r in rows]
    return dict(schema="track/1",mode="speech",source="provided",duration=sf.info(wav).duration,
                audio_sha256=d["audio_sha256"],timeline=rows,review=pending),script_text(script)


def revise(texts,prior):
    """Keep exact take, delivery, direction, tempo and gap on unchanged lines."""

    import ming_direction as md
    plan=md.cues(texts)
    if not prior:
        return plan
    base=read(prior)
    md.validate(base)
    require(all(x.get("lock") for x in base),"上版必须提供原 picks 锁")
    old=[x["text"] for x in base]
    for a,b,size in SequenceMatcher(None,old,texts,autojunk=False).get_matching_blocks():
        for offset in range(size):
            plan[b+offset]=dict(base[a+offset],id=b+offset+1)
    return plan


def previous(work,prior,new_takes):
    if prior or new_takes or not work.exists():
        return prior
    for item in sorted(work.iterdir(),key=lambda x:x.name,reverse=True):
        if item.name.isdigit() and (item/"packed.json").is_file():
            path=item/"voice.picks.json"
            require(sha(path)==read(item/"packed.json")["picks"],"上版选遍记录变化，请指定 --prior")
            return path
    require(not any(x.name.isdigit() for x in work.iterdir()),"未找到成功交付的旧版，请指定 --prior 或 --new-takes")
    return None


