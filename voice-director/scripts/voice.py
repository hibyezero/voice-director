"""Local Windows reference preparation, audition and timed narration."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
HOME=Path(os.getenv("VD_HOME",str(HERE.parents[0]/"voice-data" if (HERE/"engine").is_dir() else HERE.parents[3]/"tmp/voice-director"))).resolve()
os.environ["VD_HOME"]=str(HOME)
scratch=HOME/"work"/"temp"
scratch.mkdir(exist_ok=True,parents=True)
os.environ.update(TMP=str(scratch),TEMP=str(scratch),TMPDIR=str(scratch))
import tempfile
tempfile.tempdir=str(scratch)
if (HERE/"engine").is_dir():
    sys.path.insert(0,str(HERE/"engine"))
else:
    tools=HERE.parents[3]/"tools"
    sys.path[:0]=[str(tools),str(tools/"video_drawers")]
import numpy as np
import ref_clean
import voice_readings
from scipy.signal import butter,sosfiltfilt
import soundfile as sf
import baba_voice as bv, ming_direction as md, video_pronunciation as pron
import tracks as tr, speech, voice_readback
from voice_pool import pool

RATE=48000
MODEL="fcf2aa25e8e9cf2065a936e506581735c64d6255fb7869f09fbb61a2dde09aa1"
NOISE="ae3f7411e1e6a884f839a4a145c394408398f09854dbc1216ee02faafc98a17b"
GT=HOME/"gtcrn_simple.onnx"

def run(argv,**kw):
    return subprocess.run(list(map(str,argv)),timeout=120,check=True,stdout=subprocess.PIPE,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),**kw).stdout

def doctor():
    import importlib.util
    print("参考音增强", "GTCRN" if GT.is_file() and tr.sha(GT)==ref_clean.HASH and importlib.util.find_spec("onnxruntime") else "仅轻降噪，检查 gtcrn_simple.onnx 和 onnxruntime")
    files={bv.DEFAULT_RNNOISE_MODEL:NOISE,bv.ming_tts.DEFAULT_MODEL:MODEL,
           **{md.kk.SKILL/k:v for k,v in md.kk.PINS.items()}}
    for path,digest in files.items():
        tr.require(path.is_file() and tr.sha(path)==digest,f"缺失或版本不符 {path}")
    tr.require(b"arnndn" in run([bv.resolve_ffmpeg_bin(),"-hide_banner","-filters"]),"FFmpeg 缺 arnndn")
    for name in ("audiocpp_server.exe","audiocpp_cli.exe"):
        tr.require((bv.MING_BIN_DIR/name).is_file(),name)
    print(run([bv.MING_BIN_DIR/"audiocpp_cli.exe","--list-devices"],stderr=subprocess.STDOUT).decode(errors="replace")[-280:])
    for m in ("Qwen3-ASR-0.6B","Qwen3-ForcedAligner-0.6B"):
        tr.require((voice_readback.MODELS/m/"model.safetensors").is_file(),m)
    run([pron.ASR,"-B","-c","from qwen_asr import Qwen3ASRModel; import soundfile"])
    print("基础环境通过。可选发音提示文件",all((md.voice_phonetic.ROOT/f).is_file() for f in md.voice_phonetic.FILES),
          "英文词典",pron.vocab.CMU.is_file())

def db(v):
    return 20*np.log10(np.maximum(1e-7,v))

def levels(x):
    blocks=x[:len(x)//960*960].reshape(-1,960)
    return db(np.sqrt(np.mean(blocks**2,axis=1)))

def measure(x):
    floor,top=np.percentile(levels(x),[10,92])
    return dict(seconds=round(len(x)/RATE,4),peak_db=round(float(db(np.max(abs(x)))),2),
                quiet_db=round(float(floor),2),contrast_db=round(float(top-floor),2),
                clipped=int(np.sum(abs(x)>=.999)))

def cuts(x):
    # Prefer entire utterances separated by >=160 ms of quiet. Never cut a word to hit 5 s.
    lv=levels(x)
    hi=np.percentile(lv,99)
    threshold=max(-60,min(hi-14,np.percentile(lv,10)+9))
    active=np.flatnonzero(lv>threshold)
    tr.require(len(active)>12 and hi>-52,"有效语音过少")
    bounds={max(0,int(active[0]-8)*960),min(len(x),int(active[-1]+9)*960)}
    for a,b in zip(active,active[1:]):
        if b-a>=9: bounds.add(int((a+b+1)//2)*960)
    bounds=sorted(bounds)
    candidates=[]
    for i,a in enumerate(bounds):
        for b in bounds[i+1:]:
            if b-a>RATE*12: break
            part=active[(active>=a//960)&(active<b//960)]
            if not len(part): continue
            l=max(a,int(part[0]-6)*960)
            r=min(b,int(part[-1]+8)*960)
            sec=(r-l)/RATE
            if 3.4<=sec<=6.6 and len(part)*.02/sec>.42:
                m=measure(x[l:r])
                if m["clipped"]/(r-l)>.001: continue
                score=abs(sec-5)+2*(1-len(part)*.02/sec)+.05*m["clipped"]
                candidates.append((round(score,3),l,r))
    tr.require(candidates,"请用 --start 和 --seconds 选约 5 秒的完整单人短句，避免削波或过长停顿")
    return sorted(candidates)

def norm(x):
    gain=min(.87/max(abs(x)),10**((-23-bv.measure_lufs(x,RATE))/20))
    return x*gain

def denoise(x):
    # Pad the RNNoise windows, compensate the 480-sample lookahead by correlation.
    from scipy.signal import correlate
    n=len(x)
    z=np.pad(x,(7200,7200+(-n)%480)).astype("<f4")
    model=bv.DEFAULT_RNNOISE_MODEL.resolve()
    tr.require(tr.sha(model)==NOISE,"RNNoise 模型版本不符")
    raw=run([bv.resolve_ffmpeg_bin(),"-v","error","-f","f32le","-ar",RATE,"-ac",1,"-i","pipe:0",
             "-af","arnndn=m=bd.rnnn:mix=1","-f","f32le","pipe:1"],cwd=model.parent,input=z.tobytes())
    y=np.frombuffer(raw,"<f4")
    shift=int(np.argmax(correlate(y[6000:8400+n],x,mode="valid")))-1200
    tr.require(abs(shift)<1100,"净音对齐不稳定")
    return norm(.45*x+.55*y[7200+shift:7200+shift+n])

def prepare(a):
    tr.require(0<a.seconds<=90 and a.start>=0,"选择 90 秒以内的素材区间")
    buf=run([bv.resolve_ffmpeg_bin(),"-v","error","-nostdin","-ss",a.start,"-i",a.input.resolve(),
             "-map","0:a:0","-t",a.seconds,"-ar",RATE,"-ac",1,"-f","f32le","pipe:1"])
    x=np.frombuffer(buf,"<f4").astype(float)
    tr.require(len(x)>=RATE*3 and np.isfinite(x).all(),"素材太短或损坏")
    ranked=cuts(x)
    with tr.fresh(a.out) as folder:
        rows={}
        for i,(score,l,r) in enumerate(ranked[:a.top],1):
            raw=x[l:r]
            clean=norm(sosfiltfilt(butter(2,70,fs=RATE,btype="highpass",output="sos"),raw-raw.mean()))
            m=measure(clean)
            variants={"dry":norm(raw)}
            if a.clean in ("on","clear") or (a.clean=="auto" and (m["quiet_db"]>-58 or m["contrast_db"]<27)):
                try:
                    variants["clear"]=norm(ref_clean.enhance(variants["dry"],GT))
                except (ImportError,OSError,ValueError,RuntimeError) as exc:
                    if a.clean=="clear": raise RuntimeError("要求 GTCRN 净音，未生成。请检查 onnxruntime、fetch.py clean 和录音质量") from exc
                    print("参考音增强不可用，改用轻降噪",str(exc)[:140])
                    variants["light"]=denoise(clean)
            for kind,y in variants.items():
                key=f"{i}-{kind}"
                file=folder/(key+".wav")
                sf.write(file,y,RATE,subtype="PCM_16")
                rows[key]=dict(start=round(a.start+l/RATE,4),end=round(a.start+r/RATE,4),
                    method={"dry":"level only","light":"RNNoise fallback","clear":"GTCRN"}[kind],
                    source=measure(raw),processed=measure(y),sha256=tr.sha(file),score=score)
        heard=pron.hear([folder/(k+".wav") for k in rows],folder,"ref-asr")
        for key,row in zip(rows,heard,strict=True):
            rows[key]["asr"]=row["heard"]
            if not key.endswith("-dry"):
                dry=rows[key.split("-")[0]+"-dry"]["asr"]
                rows[key]["check_words"]=not row["heard"] or md.norm(dry)!=md.norm(row["heard"])
                if rows[key]["check_words"]: print("请对照原声检查净音是否丢字",key)
            (folder/(key+".txt")).write_text(row["heard"],"utf8")
        for f in folder.glob("ref-asr.*"): f.unlink()
        tr.write(folder/"choices.json",dict(source=tr.sha(a.input),candidates=rows))
        print(json.dumps(rows,ensure_ascii=False,indent=2))

def candidate(folder,name):
    row=tr.read(folder/"choices.json")["candidates"][name]
    tr.require(name in {f"{i}-{k}" for i in range(1,4) for k in ("dry","light","clear")},"候选名错误")
    wav=folder/(name+".wav")
    tr.require(tr.sha(wav)==row["sha256"],"候选音频变动")
    text=wav.with_suffix(".txt").read_text("utf-8-sig").strip()
    tr.require(text and len(text)<180,"请核听后补全该候选的逐字文本")
    return wav,text

def audition(a):
    with tr.fresh(a.out) as folder:
        items={}
        for key in tr.read(a.choices/"choices.json")["candidates"]:
            wav,text=candidate(a.choices,key)
            target=folder/(key+".wav")
            backend=md.director_backend(a.backend)
            if backend=="cuda": bv.ensure_ming_room()
            bv.ming_tts.synthesize_cli(a.line,target,wav,text,backend=backend,seed=3143)
            items[key]=dict(wav=tr.sha(wav),text=text,trial=tr.sha(target))
        tr.write(folder/"trials.json",dict(line=a.line,items=items))

def select(a):
    wav,text=candidate(a.choices,a.pick)
    item=tr.read(a.trials/"trials.json")["items"][a.pick]
    tr.require(item==dict(wav=tr.sha(wav),text=text,trial=tr.sha(a.trials/(a.pick+".wav"))),"试音与底片不符")
    with tr.fresh(a.out) as folder:
        shutil.copyfile(wav,folder/"ref.wav")
        (folder/"ref.txt").write_text(text,"utf8")
        method=tr.read(a.choices/"choices.json")["candidates"][a.pick].get("method",a.pick)
        print("音色建档处理方式",method)
        tr.write(folder/"profile.json",dict(pick=a.pick,method=method,ref=tr.sha(wav),text=tr.sha(folder/"ref.txt"),trial=item["trial"]))

def manuscript(path):
    source=speech.script_text(path)
    texts=bv.director_parts([s.strip() for s in source.splitlines() if s.strip()])
    tr.require(texts,"空文稿")
    return source,texts

def scan(a):
    data=voice_readings.scan(*manuscript(a.script))
    with a.out.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
    print("命中句数",len(data["rows"]),"需逐处判读",sum(len(r["items"]) for r in data["rows"]))
    for r in data["rows"]:
        print(r["line"],r["text"]," ".join(f'{i["pos"]}{i["char"]}={i["suggest"] or "?"}' for i in r["items"]))

def render(a):
    p=tr.read(a.profile/"profile.json")
    print("参考音处理方式",p.get("method",p["pick"]))
    wav=a.profile/"ref.wav"
    tr.require(tr.sha(wav)==p["ref"] and tr.sha(wav.with_suffix(".txt"))==p["text"],"音色档案发生变化")
    # Isolated CLI process only, no change to any installed/default profile.
    bv.DEFAULT_REF_WAV,bv.DEFAULT_REF_TXT=wav.resolve(),wav.with_suffix(".txt").resolve()
    work=a.work.resolve()/(p["ref"]+"-"+p["text"][:16])
    tr.require(not work.is_relative_to(a.out.resolve()),"缓存不可放进交付目录")
    source,texts=manuscript(a.script)
    prior=speech.previous(work,None,a.fresh)
    plan=speech.revise(texts,prior)
    if a.readings:
        voice_readings.attach(plan,source,a.readings)
    else:
        print("沿用旧流程及锁定记录。新句未载入逐字判读表。")
    cut=work/str(time.time_ns())
    with tr.fresh(a.out) as dest:
        cut.mkdir(parents=True)
        tr.write(cut/"plan.json",plan)
        report=md.produce(list(enumerate(texts,1)),cut/"voice.wav",plan=cut/"plan.json",
                          cache=work/"cache",backend=a.backend)
        picks=tr.read(cut/"voice.picks.json")
        for x,y in zip(plan,picks,strict=True):
            tr.require("lock" not in x or x["lock"]==y["lock"],"锁定句有变化")
        track,script=speech.import_directed(a.script,cut/"voice.wav",cut/"voice.direction.json")
        voice_readings.annotate(plan,track)
        tr.seal(dest,track,script,cut/"voice.wav")
    tr.write(cut/"packed.json",dict(picks=tr.sha(cut/"voice.picks.json"),pack=tr.sha(a.out/"files.json")))
    if "pace" in report:
        attempts=report["pace"]["attempts"]
        chosen=[r["line"] for r in attempts if r["decision"]=="selected"]
        print("语速试录",len(attempts),"采用句号",chosen,"明细",cut/"voice.direction.json")
    print("synth",report["synth"],"locked",sum("lock" in x for x in plan),"seconds",track["duration"],"review",track["review"])

def main():
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest="cmd",required=True)
    sub.add_parser("doctor")
    def command(name,*args):
        parser=sub.add_parser(name)
        for arg in args: parser.add_argument(arg,type=Path)
        if name in ("audition","render"): parser.add_argument("--backend",choices=["auto","cpu","cuda"],default="auto")
        return parser
    prep=command("prepare","input","out")
    prep.add_argument("--start",type=float,default=0)
    prep.add_argument("--seconds",type=float,default=90)
    prep.add_argument("--top",type=int,choices=[1,2,3],default=2)
    prep.add_argument("--clean",choices=["auto","off","on","clear"],default="auto")
    command("audition","choices","out").add_argument("--line",default="这段声音听起来自然吗？我们再听一遍。")
    command("select","choices","trials","out").add_argument("--pick",required=True)
    command("scan","script","out")
    command("mark","table","out").add_argument("answers",nargs="*")
    render_cmd=command("render","profile","script","work","out")
    render_cmd.add_argument("--fresh",action="store_true")
    render_cmd.add_argument("--readings",type=Path)
    command("check","pack").add_argument("--receipt",type=Path)
    command("heard","pack","receipt").add_argument("lines",type=int,nargs="+")
    a=cli.parse_args()
    if a.cmd=="doctor": doctor()
    elif a.cmd=="scan": scan(a)
    elif a.cmd=="mark": voice_readings.mark(a.table,a.out,a.answers)
    elif a.cmd=="check":
        track=tr.verify(a.pack)
        tr.ready(a.pack,track,a.receipt)
        print("包校验通过。请听检最终音频。")
    elif a.cmd=="heard": tr.listen(a.pack,a.receipt,a.lines)
    else: {"prepare":prepare,"audition":audition,"select":select,"render":render}[a.cmd](a)

if __name__=="__main__":
    try: main()
    finally: pool.close()
