# Voice Director 第三方来源与许可

Voice Director 的非商用许可只适用于本项目有权授权的内容。下列项目、模型、词典和工具保留各自的版权与许可。发布包提供适配代码、下载入口和署名，模型权重、词典、外部脚本、可执行文件和 Python 依赖另行获取。

## 工作流程与脚本来源

**[开口 Kaikou](https://github.com/syydaniel/kaikou/tree/5afc3b0fe31617483128b601aae612a6c9571baa) · Yiyang（syydaniel）**  
Voice Director 参考了开口逐句生成、多遍回听选取、区分朗读稿与显示稿、按实际发声间隔安排停顿的做法。本项目改用本地 Ming 合成，由 Qwen 识别和对齐。适配层按开口的稿件格式和对齐缓存约定写入结果，再调用下列脚本。

| 开口原文件 | 运行时用途 |
| --- | --- |
| [lint_script.py](https://github.com/syydaniel/kaikou/blob/5afc3b0fe31617483128b601aae612a6c9571baa/tools/lint_script.py) | 检查稿件、断句与字幕长度 |
| [pace.py](https://github.com/syydaniel/kaikou/blob/5afc3b0fe31617483128b601aae612a6c9571baa/tools/pace.py) | 整理句首、句尾和句内停顿，平移相应的字级时间 |
| [timeline.py](https://github.com/syydaniel/kaikou/blob/5afc3b0fe31617483128b601aae612a6c9571baa/tools/timeline.py) | 按实际发声间隔拼接音轨，生成时间轴 |

`fetch.py small` 从开口固定提交下载这三个原文件。适配层校验 SHA-256 后以独立进程执行。[开口的工具来源说明](https://github.com/syydaniel/kaikou/blob/5afc3b0fe31617483128b601aae612a6c9571baa/SKILL.md)将三者追溯至同一作者的[卡字 Kazi](https://github.com/syydaniel/kazi)。本项目没有另行安装卡字。

开口和卡字的代码采用 MIT，版权声明为 Copyright (c) 2026 Yiyang。其文档与指定示例媒体适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。详见[开口原许可](https://github.com/syydaniel/kaikou/blob/5afc3b0fe31617483128b601aae612a6c9571baa/LICENSE)、[随包保留的副本](voice-director/third_party/kaikou/LICENSE)和[卡字许可](https://github.com/syydaniel/kazi/blob/main/LICENSE)。

## 本地合成、回听与音频处理

| 来源与版本 | 用途与许可 |
| --- | --- |
| [inclusionAI · Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) · [原项目](https://github.com/inclusionAI/Ming-3.0-tts) · [audio-cpp 的 GGUF 量化版](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/tree/2eb8d37c7f10672e69c8aa33091baa04c461b66c) | 参考音克隆与逐句合成。`fetch.py models` 获取 Q8_0 权重。[量化版保留原模型 MIT 许可](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/blob/2eb8d37c7f10672e69c8aa33091baa04c461b66c/LICENSE)，Copyright (c) 2025 inclusionAI。 |
| [0xShug0 · audio.cpp v0.9.7](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.7) | 单独安装。通过命令行工具与本地服务运行 Ming。[引擎许可为 Apache-2.0](https://github.com/0xShug0/audio.cpp/blob/v0.9.7/LICENSE)。可选的 NVIDIA 运行库另见 [CUDA 12.4 条款](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html)。 |
| [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) · [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/5eb144179a02acc5e5ba31e748d22b0cf3e303b0) · [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/c7cbfc2048c462b0d63a45797104fc9db3ad62b7) | `fetch.py models` 获取两个模型，分别用于回听转写与字词时间对齐。[项目代码](https://github.com/QwenLM/Qwen3-ASR/blob/main/LICENSE)和两个模型均标明 Apache-2.0。 |
| [FFmpeg](https://ffmpeg.org/) · 安装说明采用 7.1 | 调用本地可执行文件完成转码、降噪、均衡和变速。[FFmpeg 许可](https://ffmpeg.org/legal.html)通常为 LGPL-2.1-or-later，启用 GPL 组件的构建适用 GPL。以实际构建所附条款为准。 |
| [Xiph.Org · RNNoise](https://github.com/xiph/rnnoise) · [Gregor Richards · rnnoise-models](https://github.com/GregorR/rnnoise-models/tree/3eee541a283fd3b8f81b85b1748e3b9ccbefa04d/beguiling-drafter-2018-08-30) | `fetch.py small` 获取 `bd.rnnn`，供 FFmpeg 的 [arnndn 滤镜](https://github.com/FFmpeg/FFmpeg/blob/n7.1/libavfilter/af_arnndn.c)处理成音与参考音轻降噪。[RNNoise 代码](https://github.com/xiph/rnnoise/blob/main/COPYING)采用 BSD-3-Clause。[模型仓作者声明](https://github.com/GregorR/rnnoise-models/blob/3eee541a283fd3b8f81b85b1748e3b9ccbefa04d/README.md)认为模型文件不受版权保护，未单列模型许可。 |

音频响度测量中的 K 加权滤波参考 [ITU-R BS.1770-4](https://www.itu.int/rec/R-REC-BS.1770-4-201510-S/en)。

## 可选增强与审听

- **参考音增强**。`fetch.py clean` 从 [k2-fsa · sherpa-onnx 的模型发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models)获取 `gtcrn_simple.onnx`，用 ONNX Runtime 在 CPU 上运行。模型源自 Rong Xiaobin 等人的 [GTCRN](https://github.com/Xiaobin-Rong/gtcrn)，[原仓许可为 MIT](https://github.com/Xiaobin-Rong/gtcrn/blob/main/LICENSE)。[sherpa-onnx 的 Apache-2.0 许可](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE)适用于其代码。此处只使用该发布页托管的模型。
- **拼音复核**。`fetch.py extra` 获取 [robinsonphan · sensevoice-small-zh-pinyin-dual-ctc](https://huggingface.co/robinsonphan/sensevoice-small-zh-pinyin-dual-ctc/tree/ea81ad8cd1ec56983565a09ad6ff72993dc84d26) 的 INT8 ONNX 模型和拼音表，用于部分“调”“还”读音的辅助判断。[双头模型卡](https://huggingface.co/robinsonphan/sensevoice-small-zh-pinyin-dual-ctc/blob/ea81ad8cd1ec56983565a09ad6ff72993dc84d26/README.md)标注 `other`，要求关注 SenseVoice 与训练语料 [AISHELL-1](https://www.openslr.org/33/)（Bu 等，2017，Apache-2.0）的许可和引用要求。双头模型新增部分没有单列通用授权，使用或再分发时请核对作者条款。技能不下载训练语料。
- **SenseVoiceSmall**，作者为阿里巴巴集团 FunAudioLLM / FunASR 团队。[原始模型](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) · [FunASR 模型开源协议 v1.1 及 SenseVoiceSmall 说明](https://github.com/QwenAudio/SenseVoice/blob/995f3f014d60436dd3f0272b1cad4daa6a46d35c/MODEL_LICENSE.md)。双头模型以此为基础，`extra` 另取官方的 [am.mvn](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/e8033a3ec0ea17f96bff0a25158cd6853014c70e/am.mvn) 做声学特征归一化。
- **英文发音提示**。`extra` 获取 Carnegie Mellon University 的 [CMUdict](https://github.com/cmusphinx/cmudict/tree/7479086)，仅在审听记录中提供 ARPAbet 音标。版权、两项再分发条件及免责声明见[词典原许可](https://github.com/cmusphinx/cmudict/blob/7479086/LICENSE)。
- **手动人声分离**。安装说明提到 [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui/releases)，用户可自行导出人声轨。技能不下载或调用 UVR。[UVR 6 自有代码采用 MIT](https://github.com/Anjok07/ultimatevocalremovergui/blob/master/LICENSE)，所选分离模型和第三方组件各有条款。

## Python 环境

以下列出安装说明中的直接依赖。未锁定版本的包、间接依赖及二进制包内附组件以实际安装包所附许可为准。

| 用途 | 项目与主要许可 |
| --- | --- |
| 运行环境 | [Python 3.11 · PSF 许可及相关条款](https://docs.python.org/3.11/license.html) |
| 数值与信号处理 | [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt)、[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) 的核心代码采用 BSD-3-Clause |
| 音频读写 | [SoundFile](https://pypi.org/project/soundfile/) 为 BSD-3-Clause，底层 [libsndfile](https://github.com/libsndfile/libsndfile/blob/master/COPYING) 为 LGPL-2.1 系列 |
| ONNX 推理 | [Microsoft ONNX Runtime](https://pypi.org/project/onnxruntime/) 为 MIT |
| 模型下载 | [Hugging Face Hub](https://github.com/huggingface/huggingface_hub)（`huggingface-hub<1`）为 Apache-2.0 |
| 回听与对齐 | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 核心代码为 BSD 风格许可，[torchaudio](https://github.com/pytorch/audio/blob/main/LICENSE) 为 BSD-2-Clause。[qwen-asr 0.0.6](https://pypi.org/project/qwen-asr/0.0.6/) 与 [Transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/) 为 Apache-2.0 |

## 多音字方案调研

设计逐字判读流程时查阅了 [phrase-pinyin-data](https://github.com/mozillazg/phrase-pinyin-data)、[pypinyin](https://github.com/mozillazg/python-pinyin) 和 [g2pW](https://github.com/GitYCC/g2pW)。本版使用本地高风险字清单和当前助手的上下文判断，未随包分发或在运行时加载这三项的词库、代码或模型。
