"""Ming + Kaikou, local inference. Shared cues stay separate from engine choices."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.request
from contextlib import ExitStack
from functools import cached_property

import numpy as np
import soundfile as sf

import baba_voice as bv
import kaikou_studio as kk
import video_pronunciation as pron
import voice_polyphones
import voice_readings
import voice_phonetic
import voice_pace


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def key(*data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def cues(texts):
    """Local starting points. More specific per-line cues can be supplied instead."""
    out = []
    for i, text in enumerate(texts):
        question = text.endswith(('？','?'))
        follow = i > 0 and texts[i-1].endswith(('？','?'))
        if question and follow:
            note, tempo, gap = "顺着前一句追问，一气说完，收尾干净。", .99, .68
        elif question:
            note, tempo, gap = "向熟人认真发问，前半句稍停，后半句放慢，别喊。", .91, .88
        elif text.startswith(('但','可','其实','只不过','反过来')):
            note, tempo, gap = "自然转折，前轻后重，像是在说明一个误会。", .935, .58
        elif i == len(texts)-1:
            note, tempo, gap = "把最后一句讲给面前的人听，慢一点，尾音落下。", .92, .65
        else:
            note, tempo, gap = "像在跟朋友当面聊天，顺着意思往下讲，不用播音腔。", .965, .43
        out.append(dict(id=i+1,text=text,delivery=text,direction=note,tempo=tempo,gap=gap,
                        focus=question and not follow))
    return out


def validate(lines):
    if not lines:
        raise ValueError('空文稿')
    for line in lines:
        text = line['text']
        delivery = line.get('delivery',text)
        if not text.strip() or any(re.search(r'[{}|*\r\n]',s) or s.startswith(('#','[','@gap'))
                                   for s in (text,delivery)):
            raise ValueError('请检查开口稿件的保留符号')
        normalize = lambda s: re.sub(r'[\s，。！？、；：…,.!?]','',s)
        if normalize(text) != normalize(delivery):
            raise ValueError('改读法不能改原稿字词')
        if not .86 <= line.get('tempo',.95) <= 1.12 or not 0 <= line['gap'] <= 10:
            raise ValueError('语速或停顿超出范围')
        if 'pick' in line or 'extra' in line:
            raise ValueError('旧版指定遍数请走开口全量模式。精简模式按音频指纹锁定。')
        if line.get('lock') and line['lock'].get('take') not in (1,2,3,4):
            raise ValueError('锁定遍号应在 1 到 4 之间')


def norm(t):
    return re.sub(r'[^a-z0-9㐀-鿿]','',t.casefold()).replace('它','他').replace('她','他')


def key_spelling(text):
    # A spoken Control + letter can be transcribed as Ctrl. Restrict the alias
    # to a keyboard chord and keep the original ASR text, timing and key letter.
    return re.sub(r'(?<![a-z0-9_])control(?=\s*加\s*[a-z](?![a-z0-9_]))',
                  'Ctrl',text,flags=re.I|re.ASCII)


def timing_text(spoken, row, original=None):
    """Only use boundaries supplied by Qwen. Never split one time interval by guessing."""
    say = spoken.replace("A I", "AI")
    words = row.get("words") or []
    heard = row.get("heard") or ""
    if not words or any(not (0 <= a <= b) for _,a,b in words):
        return None
    if any(x[1]>y[1] or x[2]>y[2] for x,y in zip(words,words[1:])):
        return None
    # A raw 2026年 may stand for 二零二六年. A different year or a lost
    # decimal/negative sign must never be accepted just because punctuation drops out.
    def alignment_key(text):
        return norm(pron.vocab.comparison_text(pron.vocab.normalized(key_spelling(text))))
    spoken_key = alignment_key(say)
    heard_key = alignment_key(heard)
    if heard_key.translate(pron.SCRIPT_VARIANTS)==spoken_key.translate(pron.SCRIPT_VARIANTS):
        heard_key = spoken_key
    if not spoken_key:
        return None
    if spoken_key != heard_key:
        # Compare on the same character positions only. Never rewrite raw ASR or
        # permit unrelated homophones elsewhere in this sentence.
        source = alignment_key(original or "")
        if len(source)!=len(spoken_key) or len(heard_key)!=len(source):
            return None
        if any(h != s and (h != o or ((o,s) not in voice_polyphones.ALIASES and (o,s) not in voice_readings.ALIASES))
               for h,s,o in zip(heard_key,spoken_key,source)):
            return None
    units = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-']*|[㐀-鿿]",say)
    if len(units)==len(words) and all(norm(u)==norm(t) for u,(t,_,_) in zip(units,words)):
        return say
    # Word tokenization may differ for brands and initials (Open AI, A P I).
    # Use a timing-only spelling. Preserve the original speech, display and evidence.
    tokens = [w[0].strip() for w in words]
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-']*|[㐀-鿿]",w) for w in tokens):
        return None
    if norm(''.join(tokens)) != norm(heard):
        return None
    if any(x in heard for x in ('%','％','$','¥','￥','+','-','负')) and norm(say)!=norm(heard):
        return None
    if not all(norm(w) for w in tokens):
        return None
    return re.sub(r'(?<=[㐀-鿿]) | (?=[㐀-鿿])', '', ' '.join(tokens))


def aligned(spoken, row):
    return timing_text(spoken, row) is not None


def director_backend(requested, server=None):
    if requested not in ('auto','cuda','cpu'):
        raise ValueError(f'未知推理后端: {requested}')
    cpu_only = requested == 'cpu' or os.getenv('CUDA_VISIBLE_DEVICES','0').strip() in ('','-1')
    if server is not None:
        # A pooled server already occupies VRAM. Do not probe again or open a second one.
        if cpu_only and server.backend != 'cpu':
            raise ValueError('已复用的服务与 CPU 限制不符')
        return server.backend
    # Explicit cuda also needs the device check that select_backend only runs in auto.
    try:
        return bv.select_backend('cpu' if cpu_only else 'auto')
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f'[ming-direction] CUDA 探测失败，回退 CPU: {exc}',flush=True)
        return 'cpu'


class Session:
    requested_backend = 'auto'

    @cached_property
    def backend(self):
        # Resolve once, after callers have had a chance to attach their pooled server.
        return director_backend(self.requested_backend,self.server)

    def __init__(self, work, resources, threads):
        self.work, self.resources, self.threads = work, resources, threads
        self.ref, self.transcript = bv.resolve_ref(None,None)
        self.identity = key(digest(self.ref),self.transcript,digest(bv.ming_tts.DEFAULT_MODEL),
                            digest(bv.ming_tts.BIN_DIR/'audiocpp_server.exe'))
        self.filter = key(digest(bv.DEFAULT_RNNOISE_MODEL),'kaikou-v3-24k-1',
                          inspect.getsource(bv.apply_v3_rnnoise_clarity),
                          inspect.getsource(Session.process))
        self.server = None
        self.owned = None
        self.counts = dict(synth=0,processed=0,asr=0)

    def generate(self, words, opts, reference_tempo=1.0):
        if getattr(self, "active_reference", 1.) != reference_tempo:
            if self.owned is not None:
                self.owned.close()
            self.owned = self.server = None
        if self.server is None:
            if self.owned is None:
                ref = self.ref
                if reference_tempo != 1.:
                    ref = voice_pace.make_reference(self.ref, self.work, reference_tempo,
                                                    bv.resolve_ffmpeg_bin())
                    self.resources.callback(ref.unlink, missing_ok=True)
                self.active_reference = reference_tempo
                self.owned = self.resources.enter_context(
                    bv.MingStage(ref,self.transcript,self.backend,self.threads))
            self.server = self.owned.start()
        body = dict(input=words,options=dict(opts,reference_text=self.transcript),
                    language='zh',model=self.server.model_id,response_format='wav')
        req = urllib.request.Request(f'http://127.0.0.1:{self.server.port}/v1/audio/speech',
            data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=120) as resp:
            data=resp.read()
        if not data.startswith(b'RIFF') or len(data)<1000:
            raise ValueError('无效的本地录音')
        self.counts['synth']+=1
        return data

    def take(self,line,n,seed,*,reference_tempo=1.):
        delivery=line.get('delivery',line['text'])
        plain,targets=pron.plan(delivery,engine='baba',check_numbers=True,literal_han=True)
        canonical=bv.ming_tts.prepare_text(plain)
        hinted,hits=voice_readings.apply(line)
        words=bv.ming_tts.prepare_text(pron.plan(hinted,literal_han=True)[0])
        opts=dict(language='zh',seed=seed+(0,823,2719,3791)[n])
        if line.get('direction'):
            opts.update(template_name='freeform',instruct=line['direction'])
        if line.get('lock'):
            reference_tempo = line['lock'].get('reference_tempo', 1.)
        if reference_tempo not in (1., .95, .90):
            raise ValueError("未知参考语速")
        identity = (self.identity if reference_tempo == 1. else
                    key(self.identity, 'ref-atempo-v1', reference_tempo))
        legacy=key(identity,line['text'],words,opts)
        if line.get('lock'):
            # Replaying an existing take never depends on today's GPU availability.
            sig=line['lock']['sig']
            if sig not in (legacy,key('cpu',legacy),key('cuda',legacy)):
                # Pre-cue locks keep their exact PCM, without claiming new guidance.
                words=bv.ming_tts.prepare_text(pron.plan(delivery)[0])
                prior=key(identity,line['text'],words,opts)
                if sig not in (prior,key('cpu',prior),key('cuda',prior)):
                    raise ValueError("录音已锁定，不能自动替换或重录")
                hits=[]
        else:
            sig=key(self.backend,legacy)
            # Unversioned recordings from the old CPU-only director are CPU hits only.
            if self.backend=='cpu' and not (self.work/(sig+'.wav')).exists():
                old=self.work/(legacy+'.wav')
                if old.is_file() and old.with_suffix('.json').is_file() and kk.read(old.with_suffix('.json'))['audio']==digest(old):
                    sig=legacy
        wav=self.work/(sig+'.wav')
        meta=wav.with_suffix('.json')
        if line.get("lock") and (line["lock"]["sig"]!=sig or not wav.exists()
                                 or not meta.exists() or digest(wav)!=line["lock"]["audio"]
                                 or kk.read(meta)["audio"]!=line["lock"]["audio"]):
            raise ValueError("录音已锁定，不能自动替换或重录")
        if not (meta.exists() and wav.exists() and kk.read(meta)['audio']==digest(wav)):
            wav.write_bytes(self.generate(words,opts,reference_tempo))
            kk.save(meta,dict(audio=digest(wav),metrics=bv.voice_metrics.analyze(wav)))
        row=kk.read(meta)
        if line.get('lock') and (line['lock']['sig']!=sig or line['lock']['audio']!=row['audio']):
            raise ValueError('锁定录音与当前词典、文稿或参数不符，请先解锁')
        return dict(row, sig=sig, text=line['text'],spoken=words,targets=targets,
                    canonical=canonical,polyphones=hits,delivery=delivery,
                    path=str(wav),take=n+1,seed=opts['seed'],reference_tempo=reference_tempo)

    def process(self,r,tempo):
        path=self.work/(key('v3',self.filter,r['audio'],tempo)+'.wav')
        meta=path.with_suffix('.json')
        if not (meta.exists() and path.exists() and kk.read(meta)['audio']==digest(path)):
            x,sr=bv.load_wav(Path(r['path']))
            x=bv.apply_v3_rnnoise_clarity(x,sr,tempo=tempo,ascii_work_dir=self.work/('rn-'+self.filter[:12]))
            x=bv.resample_to(x,sr,24000)
            x*=10**((-23.5-bv.measure_lufs(x,24000))/20)
            if np.max(abs(x))>=.99 or not np.isfinite(x).all():
                raise ValueError('单句电平异常')
            sf.write(path,x,24000,subtype='PCM_16')
            kk.save(meta,dict(audio=digest(path)))
            self.counts['processed']+=1
        r['processed']=str(path)
        r['pcm']=digest(path)

    def listen(self,rows,out,label):
        if not rows:
            return
        missing={}
        # Old audio-only Qwen CPU results remain valid for an identical PCM.
        legacy='71b650b14ed07c8fba1512e961dc81d5b1b6aaa37fa549f5f2668e4146c0f432'
        reader=digest(pron.HERE/'voice_readback.py')
        mode='cpu' if self.requested_backend=='cpu' else os.getenv('VOICE_ASR_BACKEND','auto')
        for r in rows:
            dest=self.work/(key('asr-v2',r['pcm'],reader,mode)+'.asr')
            if not dest.is_file():
                previous='4ed210ed97bc6dbb875b4561573231d175b4b49a26d10d502d4dc6d3c864cfa8'
                for sig in (key('asr-v2',r['pcm'],previous,mode),key('asr-v1',r['pcm'],legacy)):
                    old=self.work/(sig+'.asr')
                    if old.is_file():
                        dest=old
                        break
            r['cache']=str(dest)
            if not dest.exists(): missing[dest]=Path(r['processed'])
        if missing:
            if getattr(self,'owned',None) is not None:
                self.owned.before_readback()
                self.server=self.owned.server
                self.counts['ming_releases']=self.owned.releases
            result=pron.hear(list(missing.values()),out,label,backend=mode)
            receipt=out/(label+'.readback.json')
            if receipt.exists():
                self.counts.setdefault('readback',[]).append(kk.read(receipt))
            for dest,heard in zip(missing,result):
                if heard.get('heard') and heard.get('words'): kk.save(dest,heard)
            self.counts['asr']+=len(missing)
        for r in rows:
            f=Path(r['cache'])
            row=kk.read(f) if f.exists() else dict(heard='',words=[])
            r['asr']=row
            r['matched']=timing_text(r['spoken'],row,r.get('canonical')) is not None
            r['audit']=pron.inspect(Path(r['processed']),r['targets'],row,engine='baba') if r['targets'] else {}
            r['matched'] &= not (r['audit'].get('retry') or r['audit'].get('unavailable'))
            if r['matched'] and r.get('polyphones'):
                self.check_phones(r)

    def check_phones(self,r):
        # A text match remains mandatory. Phone scores never override missing words.
        if not voice_phonetic.eligible(r):
            return
        tick=time.monotonic()
        ident=key('phones-v1',r['pcm'],r['asr']['words'],r['delivery'],r['polyphones'],
                  digest(Path(voice_phonetic.__file__)))
        path=self.work/(ident+'.phones')
        try:
            if path.is_file():
                r['phones']=kk.read(path)
            else:
                r['phones']=voice_phonetic.check(r)
                kk.save(path,r['phones'])
                self.counts['phones_checked']=self.counts.get('phones_checked',0)+1
        except Exception as exc:
            self.counts['phones_error']=type(exc).__name__+': '+str(exc)[:160]
        if 'phones' not in r:
            r['phones']=[dict(result='unavailable')]
        self.counts['phones_sec']=round(self.counts.get('phones_sec',0)+time.monotonic()-tick,3)


def phone_state(take):
    results=[p['result'] for p in take.get('phones',[])]
    if 'retry' in results:
        return 'retry'
    return 'supports' if results and all(s=='supports' for s in results) else 'unknown'


def phone_review(report,picks):
    # Weak evidence is advisory. An unresolved two-window conflict must be heard.
    report['phones_listen']=[i for i,r in enumerate(picks,1)
        if any(p['result']!='supports' for p in r.get('phones',[]))]
    pending=[i for i,r in enumerate(picks,1) if phone_state(r)=='retry']
    if pending:
        stats=report['stats']
        stats.setdefault('voice_review',stats['review'])
        stats['phones_review']=pending
        stats['review']=sorted(set(stats['review']+pending))
        report['status']='flagged'


def choose(lines, studio, out, seed=3143, limit=4):
    if not 1 <= limit <= 4:
        raise ValueError("每句上限为 1 至 4 遍")
    groups=[[] for _ in lines]
    def add(i,n):
        line=lines[i]
        r=studio.take(line,n,seed)
        groups[i].append(r)
        return r

    for i,line in enumerate(lines):
        if line.get('lock'):
            add(i,line['lock']['take']-1)
        else:
            for n in range(min(2 if line.get('focus') else 1,limit)):
                add(i,n)
    # Use real speech and readback for eligibility. Keep the original
    # first-round medians solely for ranking and adjacent pitch continuity.
    base=[r['metrics'] for group in groups for r in group if bv.usable_take(r['metrics'])]
    phone_retry=set()
    for batch in range(limit):
        pending=[]
        for i,group in enumerate(groups):
            for r in group:
                if "acoustic_gate" in r: continue
                r['acoustic_gate']=bv.usable_take(r['metrics'])
                if r['acoustic_gate']:
                    studio.process(r,lines[i].get('tempo',.95))
                    pending.append(r)
        if pending:
            studio.listen(pending,out,'check'+str(batch))
        need=[]
        for i,g in enumerate(groups):
            if lines[i].get('lock') or len(g)>=limit:
                continue
            good=[t for t in g if t.get('matched')]
            if not good:
                need.append(i)
            elif i not in phone_retry and all(phone_state(t)=='retry' for t in good):
                phone_retry.add(i)
                need.append(i)
        if not need: break
        for i in need: add(i,len(groups[i]))
    if phone_retry:
        studio.counts['phones_retry']=[i+1 for i in sorted(phone_retry)]
    kk.save(out/'candidates.json',groups)
    if not base:
        base=[r['metrics'] for group in groups for r in group if r['acoustic_gate']]
    if not base:
        raise ValueError('没有可用人声，保留候选供复听')
    mf,mc=[statistics.median(m[f] for m in base) for f in ('f0','centroid')]
    states=[(0,[])]
    for i,group in enumerate(groups):
        choices=[]
        usable=[r for r in group if r.get('matched')]
        if i in phone_retry and len(group)>1 and phone_state(group[-1])!='supports':
            # A phonetic retry cannot replace a usable original with uncertain audio.
            usable=[r for r in usable if r is not group[-1]]
        if any(phone_state(r)!='retry' for r in usable):
            usable=[r for r in usable if phone_state(r)!='retry']
        for r in usable:
            m=r['metrics']
            cost=abs(m['f0']-mf)/mf + abs(m['centroid']-mc)/mc
            def link(s):
                return s[0]+(abs(m['f0']-s[1][-1]['metrics']['f0'])/mf if s[1] else 0)
            previous=min(states,key=link)
            choices.append((link(previous)+cost,previous[1]+[r]))
        if not choices:
            raise ValueError(f'第 {i+1} 句回读未通过，保留候选供复听，不交付错稿')
        states=choices
    picks = min(states,key=lambda pair:pair[0])[1]
    if os.environ.get("VD_AUTO_PACE", "1") != "0":
        voice_pace.refine(studio,lines,picks,groups,out,seed,limit,phone_state,bv.usable_take)
        if getattr(studio,"counts",{}).get("pace", {}).get("attempts"):
            kk.save(out/'candidates.json',groups)
    return picks


def assemble(lines,picks,out):
    kk.save(out/'plan.json',lines)
    kk.save(out/'selected.json',picks)
    folder=out/'fast'/'lines'
    folder.mkdir(parents=True)
    script=[]
    locked=[]
    for i,(line,r) in enumerate(zip(lines,picks),1):
        path=folder/f'L{i:03d}.wav'
        shutil.copyfile(r['processed'],path)
        if digest(path)!=r['pcm']: raise ValueError("缓存音频发生变化")
        say=timing_text(r['spoken'],r['asr'],r.get('canonical'))
        if say is None:
            raise ValueError(f'第 {i} 句缺少可信时间轴')
        kk.save(path.with_suffix('.json'),dict(say=say,dur=sf.info(path).duration))
        script.append(kk.script_pair(say,line['text'])+' | '+str(line['gap']))
        lock={k:r[k] for k in ('sig','take','audio')}
        if r.get('reference_tempo',1.) != 1.:
            lock['reference_tempo']=r['reference_tempo']
        locked.append(dict(line,lock=lock))
    kk.save(out/'locked.json',locked)
    (out/'script.txt').write_text('\n'.join(script)+'\n',encoding='utf8')
    kk.original('lint_script.py',out/'script.txt')
    kk.align(out,[r['asr'] for r in picks])
    kk.finish(lines,out)


def run(lines,work,out,threads=6,seed=3143,limit=4,*,backend="auto"):
    start=time.perf_counter()
    validate(lines)
    work,out=Path(work).resolve(),Path(out).resolve()
    work.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=False)
    old_cache,old_temp=bv.ming_tts.CACHE_DIR,tempfile.tempdir
    try:
        bv.ming_tts.CACHE_DIR=work
        tempfile.tempdir=str(work)
        with ExitStack() as resources:
            studio=Session(work,resources,threads)
            studio.requested_backend=backend
            picks=choose(lines,studio,out,seed,limit)
        assemble(lines,picks,out)
        report=dict(studio.counts,sec=round(time.perf_counter()-start,2),
                    requested_backend=backend,backend=vars(studio).get('backend') or getattr(studio.server,'backend',None),
                    cache_only=not studio.counts['synth'],
                    actual_backend=studio.backend if studio.counts['synth'] else None,
                    lines=len(lines),status="listen",stats=kk.read(out/'stats.json'))
        uncertain=[i for i,r in enumerate(picks,1) if r.get('audit',{}).get('needs_listen')]
        if uncertain:
            stats=report['stats']
            stats['digit_review']=uncertain
            stats['voice_review']=stats['review']
            stats['review']=sorted(set(uncertain+stats['voice_review']))
        phone_review(report,picks)
        if report['stats']['review']: report['status']='flagged'
        kk.save(out/'report.json',report)
        print(report,flush=True)
        return report
    finally:
        bv.ming_tts.CACHE_DIR,tempfile.tempdir=old_cache,old_temp


def produce(items, wav, *, plan="auto", cache=None, threads=6, seed=3143, limit=4, aud=None, backend="auto"):
    """Entry for personal Ming narration. Use a fresh cut, sharing only cached local takes."""
    wav=Path(wav).resolve()
    texts=[t for _,t in items]
    rows=cues(texts) if plan=="auto" else kk.read(Path(plan))
    if [l['text'] for l in rows]!=texts:
        raise ValueError("逐句读法必须和原稿完全对应")
    if len(dict(items))!=len(items):
        raise ValueError("重复句号编号")
    root=Path(cache).resolve() if cache else bv.WORK_ROOT/'directed'/key(str(wav.parent))[:20]
    cache_dir=root if cache else root/'cache'
    out=root/('cut-'+time.strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()))
    report=run(rows,cache_dir,out,threads,seed,limit,backend=backend)
    timeline=kk.read(out/'timeline.json')['lines']
    selected=kk.read(out/'selected.json')
    meta=[]
    for (number,text),tl,r,line in zip(items,timeline,selected,rows,strict=True):
        voice_polyphones.locate(text,line.get("delivery",text),r.get("polyphones",[]),tl.get("cap",[]))
        r['number']=number
        r['best_seed']=r['seed']
        if not r['audit']:
            del r['audit']
        meta.append(dict(i=number,text=text,start=tl['start'],dur=round(tl['end']-tl['start'],3),
                         gap=tl['pause']))
    if aud:
        audio, sr=sf.read(out/'sample.wav')
        for line in meta:
            a=round(line['start']*sr)
            b=round((line['start']+line['dur'])*sr)
            sf.write(Path(aud)/f"f{line['i']:02d}.wav",audio[a:b],sr,subtype='PCM_16')
    wav.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(out/'sample.wav',wav)
    review=pron.report(wav,dict(enumerate(selected,1)),meta,engine="baba")
    report.update(out_wav=str(wav),cut=str(out),timeline=meta,pronunciation=review,
                  records={str(i):dict(text=r['text'],spoken=r['spoken'],best_seed=r['seed'],
                            best_metrics=r['metrics'],best_path=r['path'],heard=r['asr']['heard'],
                            polyphones=r.get('polyphones',[]),phones=r.get('phones',[]),
                            reference_tempo=r.get('reference_tempo',1.))
                           for i,r in enumerate(selected,1)})
    kk.save(wav.with_suffix('.direction.json'),report)
    kk.save(wav.with_suffix('.picks.json'),kk.read(out/'locked.json'))
    return report
