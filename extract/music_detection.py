"""背景音乐 / 音乐床检测 —— 用于排除标准。

研究计划排除标准之一：音乐主导内容、音乐/语音比过高的片段。
本模块用 librosa 的谐波-冲击分离（HPSS）粗略估计音乐占比：
谐波成分能量 ≈ 音乐床，冲击+残差 ≈ 语音。该指标是启发式，
仅作粗筛；可疑片段交由 quality_check.py 人工抽查。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.io_utils import ROOT, get_logger, load_yaml

log = get_logger("music_detection")
CONFIG = load_yaml(ROOT / "scrape" / "config.yaml")


def music_to_speech_ratio(audio_path: str | Path) -> float:
    """估计音乐床能量与语音能量之比。值越大越可能音乐主导。"""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=22050)
    harmonic, percussive = librosa.effects.hpss(y)
    harmonic_energy = float(np.sum(harmonic ** 2))
    percussive_energy = float(np.sum(percussive ** 2))
    if percussive_energy <= 0:
        return float("inf")
    return harmonic_energy / percussive_energy


def is_music_dominant(audio_path: str | Path) -> bool:
    """按 config.yaml 阈值判断是否音乐主导（应排除）。"""
    threshold = CONFIG["exclusion"]["music_to_speech_ratio_max"]
    ratio = music_to_speech_ratio(audio_path)
    return ratio > threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="背景音乐检测")
    parser.add_argument("audio", help="wav 文件路径")
    args = parser.parse_args()
    ratio = music_to_speech_ratio(args.audio)
    verdict = "排除（音乐主导）" if is_music_dominant(args.audio) else "保留"
    print(f"音乐/语音比 = {ratio:.3f} → {verdict}")


if __name__ == "__main__":
    main()
