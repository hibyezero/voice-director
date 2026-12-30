#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量一小段语音的音色指纹：中位基频、频谱重心、浊音占比。

用途：逐段配完之后，看有没有哪一段跟别段不像（音色漂了）。
手工参考：基频、频谱重心和浊音占比随内容和语气变化。偏离中位数只提醒对比听感，不据此重录。

用法：python tools/voice_metrics.py <wav 或 目录> [...]
"""
import sys
import wave
from pathlib import Path

import numpy as np


def load(path):
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def frames(x, sr, win=0.040, hop=0.020):
    n, step = int(win * sr), int(hop * sr)
    for i in range(0, max(1, len(x) - n), step):
        yield x[i:i + n]


def analyze(path):
    x, sr = load(path)
    if len(x) < sr // 10:
        return None
    f0s, cents, rms_all = [], [], []
    for fr in frames(x, sr):
        if len(fr) < 64:
            continue
        rms = float(np.sqrt(np.mean(fr ** 2)))
        rms_all.append(rms)
        if rms < 0.01:
            continue
        # 自相关求基频
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, mode='full')[len(fr) - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(sr / 400), int(sr / 60)
        if hi >= len(ac):
            continue
        seg = ac[lo:hi]
        k = int(np.argmax(seg))
        if seg[k] < 0.30:          # 不像浊音
            continue
        f0s.append(sr / (lo + k))
        # 频谱重心
        spec = np.abs(np.fft.rfft(fr * np.hanning(len(fr))))
        freqs = np.fft.rfftfreq(len(fr), 1 / sr)
        if spec.sum() > 0:
            cents.append(float((spec * freqs).sum() / spec.sum()))
    if not f0s:
        return None
    return {
        'file': Path(path).name,
        'dur': round(len(x) / sr, 2),
        'f0': round(float(np.median(f0s)), 1),
        'centroid': round(float(np.median(cents)), 0) if cents else 0,
        'voiced': round(len(f0s) / max(1, len(rms_all)) * 100, 0),
    }


def main():
    targets = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            targets += sorted(p.glob('seg[0-9][0-9].wav'))
        else:
            targets.append(p)
    rows = [r for r in (analyze(t) for t in targets) if r]
    if not rows:
        print('没有可分析的 wav')
        return
    mf = float(np.median([r['f0'] for r in rows]))
    mc = float(np.median([r['centroid'] for r in rows]))
    print(f'{"文件":<12}{"秒":>6}{"基频Hz":>8}{"偏离":>7}{"频谱重心":>10}{"偏离":>7}{"浊音%":>7}  参考')
    for r in rows:
        df = (r['f0'] - mf) / mf * 100
        dc = (r['centroid'] - mc) / mc * 100 if mc else 0
        bad = abs(df) > 12 or abs(dc) > 15
        print(f'{r["file"]:<12}{r["dur"]:>6.2f}{r["f0"]:>8.1f}{df:>+6.0f}%'
              f'{r["centroid"]:>10.0f}{dc:>+6.0f}%{r["voiced"]:>7.0f}  {"偏离较大" if bad else "—"}')
    print(f'\n全片中位：基频 {mf:.1f} Hz · 频谱重心 {mc:.0f} Hz')


if __name__ == '__main__':
    main()
