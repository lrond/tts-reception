"""Step 2：12 维声学特征提取。

特征清单（研究计划 Step 2 表格）：
  F0 均值/标准差/范围、jitter、shimmer、HNR、语速、停顿次数/时长/密度、
  RMS 能量、咬合速率。

实现遵循计划给出的核心逻辑；voicing 阈值与 top_db 可调，
对应决策 5 的失败处理（合成声音可改用 to_pitch_cc）。

用法：
    python extract/acoustics.py path/to/audio.wav        # 单文件
    python extract/acoustics.py --batch data/raw/bilibili/audio  # 批量目录
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.io_utils import DATA_PROCESSED, get_logger, write_csv

log = get_logger("acoustics")

# 决策 5 可调参数：合成声音若有声帧不足，把 to_pitch 换成 to_pitch_cc
PITCH_METHOD = "ac"          # "ac" = to_pitch；"cc" = to_pitch_cc（更稳健）
PAUSE_TOP_DB = 30            # librosa 静音切分阈值；失败时降到 25
MIN_PAUSE_SEC = 0.2          # 短于此的间隙不计为停顿
SAMPLE_RATE = 22050


def extract_features(audio_path: str | Path) -> dict[str, float]:
    """提取单段音频的 12 维声学特征，返回特征字典。

    数值实现取自研究计划 Step 2 的参考代码，并补充异常兜底。
    """
    import librosa
    import parselmouth

    audio_path = str(audio_path)
    snd = parselmouth.Sound(audio_path)

    # —— Parselmouth / Praat：F0、jitter、shimmer、HNR ——
    pitch = (snd.to_pitch_cc() if PITCH_METHOD == "cc" else snd.to_pitch())
    point_process = parselmouth.praat.call(
        snd, "To PointProcess (periodic, cc)", 75, 500)

    f0_values = pitch.selected_array["frequency"]
    f0_values = f0_values[f0_values > 0]
    if f0_values.size == 0:
        raise ValueError(f"未检测到有声帧：{audio_path}（考虑改用 PITCH_METHOD='cc'）")

    f0_mean = float(np.mean(f0_values))
    f0_std = float(np.std(f0_values))
    f0_range = float(12 * np.log2(np.max(f0_values) / np.min(f0_values)))  # 半音

    jitter = parselmouth.praat.call(
        point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = parselmouth.praat.call(
        [snd, point_process], "Get shimmer (local)",
        0, 0, 0.0001, 0.02, 1.3, 1.6)
    harmonicity = parselmouth.praat.call(
        snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = parselmouth.praat.call(harmonicity, "Get mean", 0, 0)

    # —— Librosa：停顿检测、能量、语速 ——
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    duration = len(y) / sr
    intervals = librosa.effects.split(y, top_db=PAUSE_TOP_DB)

    pauses: list[float] = []
    for i in range(len(intervals) - 1):
        gap = (intervals[i + 1][0] - intervals[i][1]) / sr
        if gap > MIN_PAUSE_SEC:
            pauses.append(gap)

    speech_dur = sum((b - a) for a, b in intervals) / sr  # 有声总时长
    n_segments = len(intervals)

    return {
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "f0_range": f0_range,
        "jitter": float(jitter) * 100,        # 转百分比
        "shimmer": float(shimmer) * 100,
        "hnr": float(hnr),
        "speech_rate": n_segments / duration if duration else 0.0,
        "pause_count": len(pauses),
        "mean_pause_duration": float(np.mean(pauses)) * 1000 if pauses else 0.0,  # ms
        "pause_density": len(pauses) / duration if duration else 0.0,
        "rms_energy": float(np.sqrt(np.mean(y ** 2))),
        "articulation_rate": n_segments / speech_dur if speech_dur else 0.0,
        "duration_sec": duration,
    }


def extract_batch(audio_dir: Path) -> list[dict]:
    """批量提取目录下所有 wav，返回带 video_id 的特征行列表。"""
    rows: list[dict] = []
    wavs = sorted(audio_dir.rglob("*.wav"))
    log.info("发现 %d 个 wav 文件", len(wavs))
    for wav in wavs:
        try:
            feats = extract_features(wav)
            feats["video_id"] = wav.stem
            rows.append(feats)
        except Exception as exc:  # noqa: BLE001 — 单文件失败不中断批量
            log.error("提取失败 %s：%s", wav.name, exc)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="12 维声学特征提取")
    parser.add_argument("audio", nargs="?", help="单个 wav 文件路径")
    parser.add_argument("--batch", type=str, help="批量提取的音频目录")
    args = parser.parse_args()

    if args.batch:
        rows = extract_batch(Path(args.batch))
        out = DATA_PROCESSED / "acoustic_features.csv"
        write_csv(rows, out)
        log.info("已写入 %s（%d 段）", out, len(rows))
    elif args.audio:
        feats = extract_features(args.audio)
        for k, v in feats.items():
            print(f"  {k:24s} {v}")
    else:
        parser.error("请提供单个 wav 路径，或用 --batch 指定目录")


if __name__ == "__main__":
    main()
