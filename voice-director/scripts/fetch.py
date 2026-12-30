"""Download pinned dependencies only. Run explicitly, never from narration."""
import argparse, hashlib, os, shutil, tempfile, urllib.request
from pathlib import Path

here=Path(__file__).resolve().parent
root=Path(os.getenv("VD_HOME",str(here.parent/"voice-data" if (here/"engine").is_dir() else here.parents[3]/"tmp/voice-director"))).resolve()
raw="https://raw.githubusercontent.com/"
hf="https://huggingface.co/"
kk=raw+"syydaniel/kaikou/5afc3b0fe31617483128b601aae612a6c9571baa/tools/"
dual=hf+"robinsonphan/sensevoice-small-zh-pinyin-dual-ctc/resolve/ea81ad8cd1ec56983565a09ad6ff72993dc84d26/sensevoice_dual/"
small={
"bd.rnnn":(raw+"GregorR/rnnoise-models/3eee541a283fd3b8f81b85b1748e3b9ccbefa04d/beguiling-drafter-2018-08-30/bd.rnnn","ae3f7411e1e6a884f839a4a145c394408398f09854dbc1216ee02faafc98a17b"),
"kaikou/lint_script.py":(kk+"lint_script.py","5099ee0b3c0c0b0bc61c4c5e3286adab32be763f605cf28d9481acfe8df0e5dd"),
"kaikou/pace.py":(kk+"pace.py","1038009d1c3bc9c3c4255b1148235d4de45e0c9b8906761298115d93d75c646e"),
"kaikou/timeline.py":(kk+"timeline.py","c54b82c2ad8c69a62fab65080af9a2f3991145bdb661a0de444bb2b35a9cd10c")}
from ref_clean import HASH
clean={"gtcrn_simple.onnx":("https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",HASH)}
extra={
"cmudict.dict":(raw+"cmusphinx/cmudict/7479086/cmudict.dict","81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"),
"phones/am.mvn":(hf+"FunAudioLLM/SenseVoiceSmall/resolve/e8033a3ec0ea17f96bff0a25158cd6853014c70e/am.mvn","29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"),
"phones/vocab_pinyin.json":(dual+"data/vocab_pinyin.json","8f9060fab8b31dec4920132d9d2aebde3fa77b4d6ff815ef2d1e59cf4b3d2ddf"),
"phones/sensevoice_dual_int8.onnx":(dual+"outputs/sensevoice_dual_int8.onnx","ed3c7db2468b99fd3811578fff6000c990875c22b1e93abcd08f9c05bc61a93a")}

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,"sha256").hexdigest()

def fetch(name,url,digest):
    dst=root/name
    if dst.exists():
        if sha(dst)!=digest: raise ValueError(f"已有不同文件，保留原样 {dst}")
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as d:
        f=Path(d)/'data'
        with urllib.request.urlopen(url,timeout=90) as src,f.open('xb') as out:
            shutil.copyfileobj(src,out)
        if sha(f)!=digest: raise ValueError("校验失败 "+name)
        f.rename(dst)
        print(name,"OK")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=["small","extra","models","clean"])
    group=parser.parse_args().group
    if group=="models":
        from huggingface_hub import snapshot_download,hf_hub_download
        name="ming-3.0-tts-0.5b-q8_0.gguf"
        if not (root/name).exists():
            hf_hub_download("audio-cpp/Ming-3.0-TTS-0.5B-GGUF",name,revision="2eb8d37c7f10672e69c8aa33091baa04c461b66c",local_dir=root)
        if sha(root/name)!="fcf2aa25e8e9cf2065a936e506581735c64d6255fb7869f09fbb61a2dde09aa1":
            raise ValueError("Ming 校验不符")
        for name,rev in [("Qwen3-ASR-0.6B","5eb144179a02acc5e5ba31e748d22b0cf3e303b0"),("Qwen3-ForcedAligner-0.6B","c7cbfc2048c462b0d63a45797104fc9db3ad62b7")]:
            dst=root/name
            if dst.exists() and not (dst/".cache/huggingface").exists():
                raise FileExistsError(f"保留已有外部目录 {dst}，请手动检查或换空目录")
            snapshot_download("Qwen/"+name,revision=rev,local_dir=dst,max_workers=2)
    else:
        for name,args in {"small":small,"clean":clean,"extra":extra}[group].items(): fetch(name,*args)
