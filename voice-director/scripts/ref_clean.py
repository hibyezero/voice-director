import numpy as np
from scipy.signal import resample_poly,windows
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import hashlib

HASH="e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"

def enhance(x,model):
    """Mono 48 kHz. Match the onnx STFT; keep the original timeline and a little high end."""
    import onnxruntime as ort
    buf=Path(model).read_bytes()
    if hashlib.sha256(buf).hexdigest()!=HASH:
        raise ValueError("GTCRN 文件版本不符")
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    net=ort.InferenceSession(buf,opts,providers=["CPUExecutionProvider"])
    state={i.name:np.zeros(i.shape,np.float32) for i in net.get_inputs()[1:]}
    lo=resample_poly(x,1,3)
    hop=256
    win=np.sqrt(windows.hann(2*hop,sym=False))
    signal=np.pad(lo,(hop,hop+(-len(lo))%hop),mode="reflect")
    out=np.zeros_like(signal)
    ratios=[]
    for k in range(0,len(signal)-hop,hop):
        z=np.fft.rfft(signal[k:k+hop*2]*win)
        spec=np.stack((z.real,z.imag),axis=-1).astype(np.float32)
        result,*cache=net.run(None,dict(mix=spec[None,:,None,:],**state))
        state=dict(zip(state,cache,strict=True))
        y=result[0,:,0,0]+1j*result[0,:,0,1]
        out[k:k+hop*2]+=np.fft.irfft(y)*win
        ratios.append(min(1.,np.linalg.norm(y[96:])/(1e-7+np.linalg.norm(z[96:]))))
    low=resample_poly(out[hop:hop+len(lo)],3,1)[:len(x)]
    gain=np.interp(np.arange(len(x)),np.arange(len(ratios))*hop*3,gaussian_filter1d(ratios,1))
    high=x-resample_poly(lo,3,1)[:len(x)]
    y=low+.75*gain*high
    if not np.isfinite(y).all() or np.linalg.norm(y)<.08*np.linalg.norm(x) or len(y)!=len(x):
        raise ValueError("降噪损失过大或长度异常")
    return y
