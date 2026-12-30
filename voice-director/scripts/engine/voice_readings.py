"""Occurrence-level Mandarin review. Never call a remote model or edit the display copy."""
import hashlib
import json
from pathlib import Path
import voice_polyphones as vp
import video_pronunciation as pron

# Short, auditable list for spoken Chinese. A blank substitute means listen only.
OPTIONS = {
    "行":{"xíng":"型","háng":"航","hàng":"","héng":""},
    "还":{"hái":"孩","huán":"环"}, "调":{"tiáo":"条","diào":"掉"},
    "重":{"chóng":"虫","zhòng":"众"}, "少":{"shǎo":"","shào":"哨"},
    "弹":{"tán":"谈","dàn":"蛋"}, "长":{"cháng":"常","zhǎng":"掌"},
    "得":{"dé":"德","děi":"","de":""}, "为":{"wéi":"围","wèi":"位"},
    "着":{"zhe":"","zháo":"","zhuó":"卓","zhāo":"招"},
    "乐":{"lè":"","yuè":"月"}, "只":{"zhī":"知","zhǐ":"纸"},
    "数":{"shù":"树","shǔ":"鼠","shuò":"硕"}, "传":{"chuán":"船","zhuàn":"撰"},
    "发":{"fā":"","fà":""}, "干":{"gān":"甘","gàn":""},
    "便":{"biàn":"变","pián":""}, "量":{"liàng":"亮","liáng":"良"},
    "应":{"yīng":"英","yìng":"硬"}, "转":{"zhuǎn":"","zhuàn":"撰","zhuǎi":""},
    "解":{"jiě":"姐","jiè":"借","xiè":"谢"}, "切":{"qiē":"","qiè":"窃"},
    "都":{"dōu":"兜","dū":""}, "没":{"méi":"梅","mò":"末"},
}
# Only relevant when the spoken string differs from the original at the same position.
ALIASES={(c,t) for c,opts in OPTIONS.items() for t in opts.values() if t}


def scan(source,texts):
    protected={p for m in pron.TECH.finditer(source) for p in range(*m.span())}
    rows=[]
    cursor=0
    for n,text in enumerate(texts,1):
        start=source.index(text,cursor)
        cursor=start+len(text)
        rules={r['index']:r['reading'] for r in vp.guide(text,pron.TECH)[1]}
        items=[]
        for j,c in enumerate(text):
            if c not in OPTIONS or start+j in protected:
                continue
            items.append(dict(pos=j+1,char=c,options=list(OPTIONS[c]),suggest=rules.get(j),
                              read="",hint=False))
        if items:
            rows.append(dict(line=n,text=text,before=source[max(0,start-24):start],
                             after=source[cursor:cursor+24],items=items))
    return dict(schema="readings/1",sha256=hashlib.sha256(source.encode()).hexdigest(),rows=rows)


def check_choice(c,reading,hint):
    if type(hint)!=bool or not isinstance(reading,str) or reading not in OPTIONS[c]:
        raise ValueError(f"请给「{c}」从 options 选一个读音，hint 用 true 或 false")
    if hint and not OPTIONS[c][reading]:
        raise ValueError(f"「{c}」的 {reading} 尚无可靠提示字，保留原字并复听")


def mark(src,dest,answers):
    """Accept small, independent decisions without rewriting the entire form."""
    form=json.loads(Path(src).read_text("utf-8-sig"))
    index={f'{r["line"]}.{item["pos"]}':item for r in form["rows"] for item in r["items"]}
    seen=set()
    for answer in answers:
        key,sep,reading=answer.partition("=")
        if not sep or key not in index or key in seen:
            raise ValueError(f"无效或重复的句号.位置 {key}")
        seen.add(key)
        index[key].update(read=reading.removesuffix("+"),hint=reading.endswith("+"))
    for key,t in index.items():
        if not t["read"]: raise ValueError(f'待判读 {key} {t["char"]}')
        check_choice(t['char'],t['read'],t['hint'])
    with Path(dest).open("x",encoding="utf8") as f:
        json.dump(form,f,ensure_ascii=False,indent=2)


def apply(line):
    """Map displayed character positions to the punctuated delivery copy."""
    text=line["text"]
    delivery=line.get("delivery",text)
    if "readings" not in line:
        return vp.guide(delivery,pron.TECH)
    idx=[j for j,c in enumerate(delivery) if c.isalnum()]
    pos=dict(zip((j for j,c in enumerate(text) if c.isalnum()),idx,strict=True))
    hits=[]
    chars=list(delivery)
    for r in line["readings"]:
        j=pos[r["pos"]-1]
        c=delivery[j]
        read=r["read"]
        if c!=r["char"] or c not in OPTIONS:
            raise ValueError("读音位置和原文不符")
        check_choice(c,read,r["hint"])
        if r.get("pause") and (c,read)==("少","shǎo"):
            chars[j]=c+"、"
        elif r["hint"]:
            chars[j]=OPTIONS[c][read]
        hits.append(dict(index=j,phrase=text[max(0,r["pos"]-5):r["pos"]+4],
                         char=c,reading=read,hint=chars[j]))
    return "".join(chars),hits


def attach(plan,source,document):
    """Reject stale and incomplete forms before starting any inference."""
    template=scan(source,[r["text"] for r in plan])
    form=json.loads(Path(document).read_text("utf-8-sig"))
    decisions={}
    for row in form["rows"]:
        choices=[]
        for item in row["items"]:
            read,hint=item["read"],item["hint"]
            item["read"],item["hint"]="",False
            choices.append(dict(pos=item["pos"],char=item["char"],read=read,hint=hint,
                                suggest=item["suggest"]))
        decisions[row["line"]]=choices
    if json.dumps(form,sort_keys=True)!=json.dumps(template,sort_keys=True):
        raise ValueError("稿件、序号或建议已改变，请重新 scan，仅填写 read 和 hint")
    for n,choices in decisions.items():
        line=plan[n-1]
        prior,hits=apply(line)
        if line.get("lock"):
            # A new reading sheet should not erase existing good takes. Map
            # delivery punctuation back to display positions, as in vp.locate.
            vp.locate(line["text"],line.get("delivery",line["text"]),hits,[])
            old={h["index"]+1:h for h in hits}
            for c in choices:
                h=old.get(c["pos"])
                if not h or c["hint"] or c["read"]!=h["reading"]: continue
                if h["hint"]==c["char"]+"、":
                    c["pause"]=True
                elif h["hint"]==OPTIONS.get(c["char"],{}).get(c["read"]):
                    c["hint"]=True
        line["readings"]=choices
        spoken=apply(line)[0]
        if prior!=spoken:
            line.pop("lock",None)


def annotate(plan,track):
    """Store expectations in the audio-bound package. Same text is not acoustic proof."""
    pending={r["i"]:r for r in track["review"]}
    for n,(line,row) in enumerate(zip(plan,track["timeline"],strict=True),1):
        if not line.get("readings"): continue
        items=[]
        needs=[]
        chars=row.get("cap",[])
        for c in line["readings"]:
            p=c["pos"]-1
            if row["text"][p]!=c["char"]: raise ValueError("读音表错位")
            item=dict(c)
            if chars and chars[p]["s"]<chars[p]["e"]:
                item["at"]=chars[p]["s"]
            items.append(item)
            if c["char"]=="行" or c["hint"] or c["suggest"]!=c["read"] or row["text"].count(c["char"])>1:
                needs.append(f'第{c["pos"]}字「{c["char"]}」{c["read"]}')
        row["readings"]=items
        if needs:
            event=pending.setdefault(n,dict(i=n,reason="",hold=True))
            event["hold"]=True
            event["reason"]=(event["reason"]+" 核听 "+"、".join(needs)).strip()
    track["review"]=[pending[n] for n in sorted(pending)]
