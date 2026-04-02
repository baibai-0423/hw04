#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASR文件识别版本 (彻底修复解压路径错误)
解决: tarfile.extract() 保留了原始压缩包内的文件夹结构，导致文件深层嵌套
"""

import sherpa_onnx
import soundfile as sf
import os
import sys
import librosa
import urllib.request
import tarfile


def download_model():
    """
    下载并解压模型，修复解压路径错误 (平级解压，无嵌套)
    返回: model.onnx 所在的完整目录路径
    """
    # 1. 定义模型存放的根目录 (不带版本号)
    cache_root = os.path.expanduser("~/.cache/sherpa-onnx")
    
    # 2. 定义解压后的目标文件夹 (直接使用版本号文件夹)
    target_model_dir = os.path.join(cache_root, "sherpa-onnx-paraformer-zh-small-2024-03-09")
    
    # 检查模型是否已存在 (直接看目标文件)
    model_file_path = os.path.join(target_model_dir, "model.onnx")
    if os.path.exists(model_file_path):
        print(f"✅ 模型已存在，路径正确: {target_model_dir}")
        return target_model_dir

    # 3. 如果不存在，开始下载
    os.makedirs(cache_root, exist_ok=True)
    tar_filename = "model.tar.bz2"
    tar_path = os.path.join(cache_root, tar_filename)
    
    print("🔽 正在下载模型 (约38MB)...")
    urllib.request.urlretrieve("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2", tar_path)

    # 4. 关键修复：解压时去除顶层文件夹，直接平级放置 (解决路径嵌套问题)
    print("📦 正在解压模型 (修复路径)...")
    with tarfile.open(tar_path, "r:bz2") as tar:
        for member in tar.getmembers():
            # 跳过顶层文件夹，只处理文件
            if member.isfile():
                # 构造新的成员信息，去除顶层路径
                member.name = os.path.basename(member.name)
                # 解压到目标目录
                tar.extract(member, path=target_model_dir)
    
    # 删除临时压缩包
    os.remove(tar_path)
    print("✅ 模型解压完成，文件已平级放置")
    
    return target_model_dir


def init_recognizer(model_path=None):
    """
    初始化识别器 (路径绝对正确)
    """
    if model_path is None:
        model_path = download_model()
    
    if not model_path or not os.path.exists(model_path):
        raise RuntimeError("❌ 模型加载失败")

    # 直接拼接，不再处理子文件夹
    model_file = os.path.join(model_path, "model.onnx")
    tokens_file = os.path.join(model_path, "tokens.txt")
    
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"❌ 模型文件不存在: {model_file}")
    if not os.path.exists(tokens_file):
        raise FileNotFoundError(f"❌ 词表文件不存在: {tokens_file}")

    # 最新版标准API
    feat_config = sherpa_onnx.FeatureExtractorConfig(
        sample_rate=16000,
        feature_dim=80
    )
    model_config = sherpa_onnx.OfflineParaformerModelConfig(model=model_file)
    lm_config = sherpa_onnx.OfflineLMConfig(model="", scale=0.5)
    decoder_config = sherpa_onnx.OfflineCtcFstDecoderConfig(graph="", max_active=20)

    config = sherpa_onnx.OfflineRecognizerConfig(
        feat_config=feat_config,
        model_config=model_config,
        lm_config=lm_config,
        ctc_fst_decoder_config=decoder_config,
        tokens=tokens_file,
        decoding_method="greedy_search",
        max_active_paths=4,
        hotwords_score=1.5,
        debug=False
    )
    
    return sherpa_onnx.OfflineRecognizer(config)


def recognize_file(recognizer, audio_path):
    """识别音频"""
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, audio)
    recognizer.decode_stream(stream)
    return stream.result.text


def main():
    """主函数"""
    # 音频路径 (Codespaces 相对路径)
    default_audio = "audio/cloned_voice.mp3"
    
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
    else:
        audio_path = default_audio
    
    if not os.path.exists(audio_path):
        print(f"❌ 错误: 音频文件不存在 {audio_path}")
        return
    
    print("=" * 60)
    print("🎙️ Sherpa-ONNX 语音识别 (修复版)")
    print("=" * 60)
    
    print("\n[1/3] 初始化识别器...")
    recognizer = init_recognizer()
    
    print(f"\n[2/3] 识别音频: {audio_path}")
    result = recognize_file(recognizer, audio_path)
    
    print("\n[3/3] 识别结果：")
    print("-" * 60)
    print(result)
    print("-" * 60)
    
    with open("recognition_result.txt", "w", encoding="utf-8") as f:
        f.write(result)
    
    print(f"\n✅ 结果已保存至 recognition_result.txt")


if __name__ == "__main__":
    main()