#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASR文件识别版本
用于识别剪映导出的配音音频或自主录制音频
"""

import sherpa_onnx
import soundfile as sf
import os
import sys


def download_model():
    """
    自动下载预训练模型
    模型保存路径: ~/.cache/sherpa-onnx
    """
    import urllib.request
    import tarfile
    
    model_dir = os.path.expanduser("~/.cache/sherpa-onnx/paraformer-zh-small")
    
    if os.path.exists(model_dir):
        print(f"模型已存在: {model_dir}")
        return model_dir
    
    os.makedirs(model_dir, exist_ok=True)
    
    # 下载中文Paraformer小模型（约38MB）
    base_url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2"
    
    tar_path = os.path.join(model_dir, "model.tar.bz2")
    
    print("正在下载模型（约38MB）...")
    urllib.request.urlretrieve(base_url, tar_path)
    
    print("解压模型...")
    with tarfile.open(tar_path, "r:bz2") as tar:
        tar.extractall(model_dir)
    
    os.remove(tar_path)
    print("模型准备完成")
    
    return os.path.join(model_dir, "sherpa-onnx-paraformer-zh-small-2024-03-09")


def init_recognizer(model_path=None):
    """
    初始化语音识别器
    """
    if model_path is None:
        model_path = download_model()
    
    # 模型文件路径
    model_file = os.path.join(model_path, "model.onnx")
    tokens_file = os.path.join(model_path, "tokens.txt")
    
    # 检查文件
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"模型文件不存在: {model_file}")
    if not os.path.exists(tokens_file):
        raise FileNotFoundError(f"词表文件不存在: {tokens_file}")
    
    # 创建识别器配置
    config = sherpa_onnx.OfflineRecognizerConfig(
        paraformer=sherpa_onnx.OfflineParaformerModelConfig(
            model=model_file
        ),
        tokens=tokens_file,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        debug=False
    )
    
    recognizer = sherpa_onnx.OfflineRecognizer(config)
    return recognizer


def recognize_file(recognizer, audio_path):
    """
    识别单个音频文件
    """
    # 读取音频
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    
    # 如果是立体声，转换为单声道
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    # 重采样到16kHz（如果必要）
    if sample_rate != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000
    
    # 创建音频流
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, audio)
    
    # 识别
    recognizer.decode_stream(stream)
    
    return stream.result.text


def main():
    # 默认音频路径（任务二生成的配音）
    default_audio = "../audio/cloned_voice.mp3"
    
    # 支持命令行参数指定音频
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
    else:
        audio_path = default_audio
    
    # 检查文件
    if not os.path.exists(audio_path):
        print(f"错误: 音频文件不存在: {audio_path}")
        print(f"请确保文件路径正确，或使用: python asr_file.py <音频路径>")
        sys.exit(1)
    
    print("=" * 50)
    print("Sherpa-ONNX 语音识别（文件版）")
    print("=" * 50)
    
    # 初始化
    print("\n[1/3] 初始化识别器...")
    recognizer = init_recognizer()
    
    # 识别
    print(f"[2/3] 识别音频: {audio_path}")
    result = recognize_file(recognizer, audio_path)
    
    # 输出结果
    print("\n[3/3] 识别结果:")
    print("-" * 50)
    print(result)
    print("-" * 50)
    
    # 保存结果
    output_file = "recognition_result.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"音频文件: {audio_path}\n")
        f.write(f"识别结果:\n{result}\n")
    
    print(f"\n结果已保存至: {output_file}")


if __name__ == "__main__":
    main()