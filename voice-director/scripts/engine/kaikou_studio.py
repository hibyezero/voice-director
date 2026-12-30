"""Studio adapter for Kaikou. Local Ming takes only, no external speech service."""
import argparse, difflib, hashlib, json, re, subprocess, sys, tempfile, urllib.request
import numpy as np
import soundfile as sf
from pathlib import Path
import baba_voice as bv
import video_pronunciation as pron

import os
SKILL=Path(os.environ["VD_HOME"])/"kaikou"
PINS={"lint_script.py":"5099ee0b3c0c0b0bc61c4c5e3286adab32be763f605cf28d9481acfe8df0e5dd",
      "pace.py":"1038009d1c3bc9c3c4255b1148235d4de45e0c9b8906761298115d93d75c646e",
      "timeline.py":"c54b82c2ad8c69a62fab65080af9a2f3991145bdb661a0de444bb2b35a9cd10c"}

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False,indent=2),encoding="utf8")

def original(name, *args):
    script=SKILL/name
    if hashlib.sha256(script.read_bytes()).hexdigest()!=PINS[name]:
        raise RuntimeError("Kaikou version changed. Review before running "+name)
    check=subprocess.run([sys.executable,"-I","-B","-X","utf8",str(script),*map(str,args)],
                   timeout=120,creationflags=subprocess.CREATE_NO_WINDOW,check=True,
                   stdout=subprocess.PIPE)
    print(check.stdout.decode("utf8").strip(),flush=True)

def script_pair(say, display):
    # Keep unmodified text as individual alignment units. Only mark differing spans.
    if say==display:return say
    chunks=[]
    for op,i,j,k,l in difflib.SequenceMatcher(None,say,display,autojunk=False).get_opcodes():
        chunks.append(say[i:j] if op=='equal' else '{'+say[i:j]+'=>'+display[k:l]+'}')
    return ''.join(chunks)

def align(out, readings=None):
    folder=out/'fast'
    files=sorted((folder/'lines').glob('L*.wav'))
    cache=folder/'align'
    cache.mkdir(exist_ok=True)
    # Qwen3 forced alignment via the shared offline worker, on the exact post-tempo 24k waveform.
    if readings is None:
        readings=pron.hear(files,out,'alignment')
    if len(readings)!=len(files):
        raise ValueError('Wrong readback count')
    save(out/'alignment.json',readings)
    for f,row in zip(files,readings):
        say=read(f.with_suffix('.json'))['say']
        key=lambda buf: hashlib.sha1(buf).hexdigest()[:12]
        name=key(say.encode())+'_'+key(f.read_bytes())+'.json'
        items=[dict(t=w,s=a,e=b) for w,a,b in row['words']]
        units=re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-']*|[㐀-鿿]",say)
        same=lambda t: re.sub(r"[^a-z0-9㐀-鿿]","",t.lower()).replace("她","他").replace("它","他")
        if same(say)!=same(row["heard"]):
            raise ValueError(f"{f.name} needs review: {row['heard']}")
        if len(units)==len(items):
            for u,t in zip(units,items):
                if same(t["t"])==same(u):t["t"]=u
        if not items: raise ValueError("Missing alignment for "+str(f))
        save(cache/name,items)

def finish(lines,out):
    paced=out/'paced'
    if paced.exists():
        raise FileExistsError('Use a fresh output directory for each assembly.')
    original('pace.py',out/'fast',paced,'--report',out/'pace.tsv')
    if len(list((paced/'align').glob('*.json')))!=len(lines):
        raise RuntimeError("Missing alignment")
    original('timeline.py',out/'script.txt',paced,out/'timeline.json','--speech-gap',
             '--lead','0.26','--tail','0.12','--wav',out/'assembled.wav')
    timeline=read(out/'timeline.json')
    assert all(t['real'] for t in timeline['lines'])
    assert [l['text'] for l in lines]==[t['show'] for t in timeline['lines']]
    x,s=sf.read(out/'assembled.wav')
    x=bv.resample_to(x,s,44100)
    for _ in range(4):
        x*=10**((-14-bv.measure_lufs(x,44100))/20)
        x=bv.soft_limit(x,ceiling_db=-1.75,knee_db=-3.5)
    x*=10**(min(0,(-1.6-bv.measure_true_peak_dbtp(x))/20))
    sf.write(out/'sample.wav',x,44100,subtype='PCM_24')
    result=bv.measure_audio_stats(x,44100)
    assert abs(result["lufs"]+14)<.65 and result["true_peak_dbtp"]<=-1.5
    result['review']=[i+1 for i,r in enumerate(read(out/'selected.json')) if not r['acoustic_gate']]
    save(out/'stats.json',result)
    print(result)


