# 中文配音导演 · Voice Director v3.1.0

[正式发行版](https://github.com/hibyezero/voice-director/releases/tag/v3.1.0) · [非商用授权](LICENSE) · [参考与致谢](THIRD_PARTY_NOTICES.md)

从单人录音建中文音色档案，用 Ming 配音、回听、局部纠音，并导出净音、时间轴与字幕。

## 适用环境与下载

- **适用平台**　Windows x64 / Python 3.11
- **发行包**　[voice-director-v3.1.0.zip](https://github.com/hibyezero/voice-director/releases/download/v3.1.0/voice-director-v3.1.0.zip)
- **仓库**　`hibyezero/voice-director`
- **安装说明**　[下载与配置](voice-director/references/setup.md)

> 外部推理引擎与模型需按安装说明另行下载配置，不包含在发行包内。

## v3.1.0 新增自动语速协调

有时上一句还在慢慢解释，下一句忽然一口气冲到底。新版会比较整篇和附近句子的实际语速，优先给偏快的句子再录一遍。它临时调整参考音的节奏，让 Ming 重新朗读。其他句子的录音照常保留。

至少有四句能估算速度时自动启用。新录音通过回读、发音和节奏检查后才会替换。重录会增加耗时，提示词和自动检查也无法保证每个字都读准，交付前请听完整音轨。

**从 v3.0.0 升级**　解压到新目录，沿用原来的 `VD_HOME`、音色档案和本期缓存。旧选遍继续锁定。想比较新旧策略，请在新工作目录试录，设 `VD_AUTO_PACE=0` 可关闭自动试录。还调整了验证码、编号等数字场景中「一」的读法。

## 本版能力

- **建档试音**　从单人清晰录音提取参考片段（支持干声 `dry` 与降噪对照 `clear`），校准逐字稿后同句试音建档。
- **24 个重点字逐处判读**　`scan` 仅查本地清单、不请求外部 AI 接口，标出高风险多音字与位置坐标。
- **当前助手上下文复核**　由当前对话助手结合前后文逐处核对并填写读音，避免硬套默认规则。
- **错后局部重录**　只有回听确实读错才给该处加 `+`（仅注入同音提示，显示稿保留原字）。沿用同一期缓存重跑，未改动句子保持原选遍与原始录音不变。
- **交付导出**　输出净音（`voice.wav`）、字幕（`voice.srt`）、时间轴（`track.json`），以及 `script.txt`、`files.json` 和实际生成的复听文件。

## 快速开始

先按[安装说明](voice-director/references/setup.md)安装程序和模型，解压后进入含 SKILL.md 的目录。让当前 AI 助手使用 [voice-director](voice-director/SKILL.md)，或在 PowerShell 执行以下步骤。

```powershell
$env:VD_HOME = Join-Path $PWD "voice-data"
$env:VD_ASR_PY = Join-Path $env:VD_HOME "asr\Scripts\python.exe"
$py = Join-Path $env:VD_HOME "main\Scripts\python.exe"
$voice = ".\scripts\voice.py"
& $py $voice doctor
```

## 一次建档

1. 先听原录音。优先用自然、清楚、没有配乐的单人说话片段。可直接输入 WAV、MP3、M4A 或视频。默认读第一条音轨前 90 秒，可用 --start 30 --seconds 20 选区。重叠人声、强混响或背景音乐先按安装页处理。
2. 按停顿、削波和语音占比选段，优先接近 5 秒的短句。dry 只调电平。安静段电平偏高或语音与背景差距小时，再生成 clear 供对照。clear 用 GTCRN 净化参考音，缺模型时退到 light 轻降噪。可用 --clean on 强制对照或 --clean off 只留干声。
   已听到明显背景声，优先用 --clean clear，GTCRN 不可用时会报错停下。核听连读和停顿，尤其是尾字、气声、齿音。check_words 为 true 时回听两个版本，确认没有丢字或串字。底噪明显降低但人声发空、发闷时优先换片段。新版本需要从原始录音重新 prepare 和试音，旧档案仍保持原样。

```powershell
& $py $voice prepare ".\录音.m4a" .\候选 --top 2
```

3. 听候选 WAV，对照同名 TXT 校准每个字，尤其是数字和专有名词。出现切头、吞尾、串人就重新选区。choices.json 里的 quiet_db 是安静帧电平估计，不能替代试听。
4. 同句试音，听齿音、底噪、尾字和说话习惯。优先保留像本人的版本。示例选 1-dry，实际按试听结果选。没有听音能力时交付对照样并标明待选。改过逐字稿须重新试音。

```powershell
& $py $voice audition .\候选 .\试音 --line "这段声音听起来自然吗？我们再听一遍。"
& $py $voice select .\候选 .\试音 .\音色A --pick 1-dry
```

## 每篇配音

有档案从这里开始。稿件用 UTF-8 纯口播，标题与分镜另放。每篇先运行 scan。由当前助手看前后文，逐个判读高风险字，已有建议也要核对。脚本只查本地清单，不请求 AI 接口。仅在上下文确实不足时向作者核实。无法判定、候选中缺少正确读音时不要猜。

```powershell
& $py $voice scan .\口播.txt .\清单.json
```

按扫描结果填写。以下示例稿只有「我们一行人，连一行代码都没写出来。」坐标从 1 开始，句内位置含标点和空格。工作时用实际清单里的 line、pos 和 options，勿照抄示例。可直接在副本填 read 和 hint 或用 mark 只传坐标及答案。没有命中时 mark 不加答案。原稿变动要重新 scan。

```powershell
& $py $voice mark .\清单.json .\读音.json 1.4=xíng 1.9=háng 1.12=dōu 1.13=méi
& $py $voice render .\音色A .\口播.txt .\本期缓存 .\成音01 --readings .\读音.json
& $py $voice check .\成音01
```

- 新句默认按原字自然合成。read 表示预期读音，标注本身不能保证发音。识别文字一致也可能读错。含「行」、同字重复、缺建议、推翻建议或加提示的句子进复听。听 review.wav，对照 review.srt 和 track.json 里的 readings。只有听到错读才在对应答案末加 +，如 `1.9=háng+`。这会只给该处加同音提示，显示稿保留原字。用旧表作输入只需传改动点。无可靠提示字时不要强行替换。旧录音判读不变时沿用原有的提示和停顿。
- 只有实际听过且正确才用 heard 登记。下面假设待听的是第 2、5 句。错读应返修。识别失败则查本期缓存下对应批次的候选与日志，不将试音当成终版。
- 局改沿用同一音色、同一期缓存，输出到新目录。相同顺序且未变的句子保留选遍。重复句或调序核对 plan.json 和实际录音。换选遍可在 render 后加 --fresh 忽略旧锁，已缓存的相同录音仍可能复用。

```powershell
& $py $voice heard .\成音01 .\实听01.json 2 5
& $py $voice check .\成音01 --receipt .\实听01.json
& $py $voice mark .\读音.json .\纠音.json 1.9=háng+
& $py $voice render .\音色A .\口播.txt .\本期缓存 .\成音02 --readings .\纠音.json
& $py $voice check .\成音02
```

交付 voice.wav、voice.srt、script.txt、track.json、files.json 和实际存在的复听文件。说明时长、待听句号与本次只改了哪些句子。音色档案、底片、选遍和缓存单独留存。

## 授权与声明

- **本项目自有部分**　采用 [PolyForm Noncommercial 1.0.0](LICENSE)，**仅限非商用**；商业使用请另行取得授权。
- **第三方来源与许可**　见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 请仅使用你有权处理的录音素材。

Required Notice: Copyright 2026 hibyezero
