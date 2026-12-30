# 中文配音导演 · 工具与安装

适用 Windows 10/11 x64，Python 3.11，中文单人旁白。解压后在含 SKILL.md 的目录打开 PowerShell。程序随包提供，模型、引擎和第三方脚本另取。建档与合成在本机完成。下面的命令把大文件放在当前盘，请选有足够空间、可写、全英文的路径。录音和文稿的文件名可以用中文。

## 1　准备两个 Python 环境

安装 [Python 3.11.9 x64](https://www.python.org/downloads/release/python-3119/)。使用独立回听环境可避免识别库影响配音工具。下列环境变量每次新开终端都要设置，两个虚拟环境只建一次。

```powershell
$env:VD_HOME = Join-Path $PWD "voice-data"
$env:VD_ASR_PY = Join-Path $env:VD_HOME "asr\Scripts\python.exe"
$py = Join-Path $env:VD_HOME "main\Scripts\python.exe"
$voice = ".\scripts\voice.py"
New-Item -ItemType Directory -Force "$env:VD_HOME\bin" | Out-Null
py -3.11 -m venv "$env:VD_HOME\main"
py -3.11 -m venv "$env:VD_HOME\asr"
& $py -m pip install numpy scipy soundfile onnxruntime "huggingface-hub<1"
& $env:VD_ASR_PY -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
& $env:VD_ASR_PY -m pip install "qwen-asr==0.0.6" "transformers==4.57.6" soundfile
```

上面用 CPU 回听。NVIDIA 用户可将安装 torch 那一行换成 [PyTorch 官网](https://pytorch.org/get-started/locally/) 对应 Windows、Pip、CUDA 的命令，用同一个回听环境安装 torch 和 torchaudio。Ming 合成和 Qwen 回听分别选设备。要限制回听可设 $env:VOICE_ASR_BACKEND="cpu"。详见 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 和 [qwen-asr 0.0.6](https://pypi.org/project/qwen-asr/0.0.6/)。

## 2　放入两个程序

- [FFmpeg 官网](https://ffmpeg.org/download.html) 或 [Windows 构建](https://www.gyan.dev/ffmpeg/builds/)。把支持 arnndn 的 ffmpeg.exe 放入 voice-data/bin。实测使用 7.1。
- [audio.cpp v0.9.7 发布页](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.7)。仅选一套。[CPU 便携包](https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7/audio-v0.9.7-bin-windows-x64-cpu-portable.zip) 或 [CUDA 12.4 包](https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7/audio-v0.9.7-bin-windows-x64-cuda12.4.zip) 配 [同版运行库](https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7/audio-v0.9.7-cudart-windows-x64-cuda12.4.zip)。解压后保留 DLL 和子目录，使 audiocpp_cli.exe、audiocpp_server.exe 与 ffmpeg.exe 同级。不要混入其他版本的 DLL。

## 3　下载模型和工具脚本

```powershell
& $py .\scripts\fetch.py small
& $py .\scripts\fetch.py clean
& $py .\scripts\fetch.py models
& $py $voice doctor
```

small 下载并校验 RNNoise 和开口的三个辅助脚本。models 通过 Hugging Face 下载固定版本的三个模型，合计约 4 GB，另需 Python 和运行库空间。若网络受限，可按照下表手动放置。已有自己的模型目录请使用新数据目录，避免混用。doctor 检查基础依赖、关键文件指纹与识别库导入，首次使用再跑短句试音。

| 用途 | 来源与下载 | 放在 voice-data 下 |
|---|---|---|
| 克隆 | [Ming 官方说明](https://github.com/inclusionAI/Ming-3.0-tts) · [Q8_0 模型](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/2eb8d37c7f10672e69c8aa33091baa04c461b66c/ming-3.0-tts-0.5b-q8_0.gguf) | ming-3.0-tts-0.5b-q8_0.gguf |
| 识别 | [Qwen3-ASR-0.6B 全部文件](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/5eb144179a02acc5e5ba31e748d22b0cf3e303b0) | Qwen3-ASR-0.6B/ |
| 时间对齐 | [Qwen3-ForcedAligner-0.6B 全部文件](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/c7cbfc2048c462b0d63a45797104fc9db3ad62b7) | Qwen3-ForcedAligner-0.6B/ |
| 建档前净音 | [GTCRN 项目](https://github.com/Xiaobin-Rong/gtcrn) · [sherpa-onnx 模型下载](https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx)，由 clean 校验下载，CPU 运行。升级只需安装 onnxruntime 并执行 clean | gtcrn_simple.onnx |
| 成音及备用轻降噪 | [RNNoise 模型原文件](https://raw.githubusercontent.com/GregorR/rnnoise-models/3eee541a283fd3b8f81b85b1748e3b9ccbefa04d/beguiling-drafter-2018-08-30/bd.rnnn) | bd.rnnn |
| 断句检查、停顿与时间轴 | [开口固定版](https://github.com/syydaniel/kaikou/tree/5afc3b0fe31617483128b601aae612a6c9571baa/tools) 的 lint_script.py、pace.py、timeline.py，保留原文件换行 | kaikou/ |

## 4　按需增强

- 拼音辅助与英文词典可用以下两行安装。拼音只对校准过的部分“调、还”语境提供第二意见，词典用作审听提示。来源为 [SenseVoice 双头模型](https://huggingface.co/robinsonphan/sensevoice-small-zh-pinyin-dual-ctc)、[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)、[CMUdict](https://github.com/cmusphinx/cmudict)。
```powershell
& $py -m pip install onnxruntime
& $py .\scripts\fetch.py extra
```
- 有背景音乐时可先用 [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui/releases) 导出 Vocals 再建档。人声重叠、明显混响、削波失真优先换录音片段。工具不自动分辨多人或修复已削平的波形。
- 分发时只转发原始技能压缩包。模型和第三方工具按各自来源许可获取。工作目录、档案、缓存和试音含声音数据，请留在本机。
