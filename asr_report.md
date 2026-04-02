# 开源语音识别方案调研报告

## 一、方案对比

### 1. OpenAI Whisper

| 维度 | 详情 |
|:---|:---|
| **许可协议** | MIT License |
| **语言支持** | 99种语言，多语言混合识别 |
| **模型体量** | tiny(39MB) / base(74MB) / small(244MB) / medium(769MB) / large(1550MB) |
| **推理速度** | base模型: RTX 3060上约0.5x实时（慢于实时）|
| **流式/实时** | ❌ 不支持，仅离线批处理 |
| **部署难度** | ⭐ 简单，`pip install openai-whisper` 即可 |
| **实测感受** | 准确率高，但速度慢，不适合实时场景 |

**仓库来源**: https://github.com/openai/whisper

### 2. Sherpa-ONNX

| 维度 | 详情 |
|:---|:---|
| **许可协议** | Apache 2.0 |
| **语言支持** | 中文、英文、粤语、日语等，方言支持好 |
| **模型体量** | paraformer-zh-small: 38MB |
| **推理速度** | CPU上可达5-10x实时 |
| **流式/实时** | ✅ 支持流式识别 |
| **部署难度** | ⭐⭐ 中等，需安装ONNX Runtime |
| **实测感受** | 速度快，中文准确率高，适合嵌入式部署 |

**仓库来源**: https://github.com/k2-fsa/sherpa-onnx

### 3. FunASR

| 维度 | 详情 |
|:---|:---|
| **许可协议** | MIT License |
| **语言支持** | 中文优化，支持多种中文方言 |
| **模型体量** | Paraformer-large: 220MB |
| **推理速度** | GPU上实时，CPU上1-2x实时 |
| **流式/实时** | ✅ 支持流式识别 |
| **部署难度** | ⭐⭐⭐ 较复杂，依赖ModelScope生态 |
| **实测感受** | 功能丰富，但依赖较重，部署繁琐 |

**仓库来源**: https://github.com/alibaba-damo-academy/FunASR

## 二、选型理由

选择 **Sherpa-ONNX** 作为实现方案，基于以下考量：

1. **实时性需求**: 作业要求支持麦克风实时输入，Sherpa-ONNX原生支持流式识别
2. **部署便捷**: ONNX格式跨平台，无需GPU，普通笔记本即可运行
3. **中文优化**: 针对中文语音识别有专门优化，准确率高
4. **轻量级**: 38MB模型大小，适合个人笔记本部署

## 三、环境信息

- **操作系统**: Windows 11 / macOS / Ubuntu 22.04
- **Python版本**: 3.9+
- **硬件**: CPU即可，无需GPU
- **主要依赖**: sherpa-onnx, pyaudio, soundfile