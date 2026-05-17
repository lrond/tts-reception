"""决策 5：20 段试提取声学特征的逐段质量检查。

检查清单（研究计划决策 5 表格）：
  1. F0 均值在合理范围（男 75–200 Hz；女 150–350 Hz）
  2. F0 轨道有声帧 ≥ 60%
  3. Jitter 不在地板/天花板（不在 ~0% 也不 > 5%）
  4. 停顿检测正常（15 秒以上片段至少 2 个停顿）
  5. 音频质量无异常（削波 / 音乐床污染）

通过标准：20 段中至少 18 段首次通过。
失败处理：若 > 4 段失败，把 extract/acoustics.py 的 PITCH_METHOD 改为 'cc'。

用法：
    python extract/quality_check.py --batch data/raw/bilibili/audio
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.io_utils import get_logger
from extract.acoustics import PAUSE_TOP_DB, SAMPLE_RATE
from extract.music_detection import music_to_speech_ratio

log = get_logger("quality_check")


def check_clip(audio_path: str | Path) -> dict:
    """对单段音频跑 5 项检查，返回逐项布尔结果 + 备注。"""
    import librosa
    import parselmouth

    audio_path = str(audio_path)
    snd = parselmouth.Sound(audio_path)
    pitch = snd.to_pitch()
    f0_all = pitch.selected_array["frequency"]
    f0_voiced = f0_all[f0_all > 0]

    result: dict = {"clip": Path(audio_path).name, "notes": []}

    # 检查 1：F0 均值范围（男女合并的宽松区间 75–350）
    f0_mean = float(np.mean(f0_voiced)) if f0_voiced.size else 0.0
    result["check1_f0_range"] = 75 <= f0_mean <= 350
    if not result["check1_f0_range"]:
        result["notes"].append(f"F0 均值 {f0_mean:.1f}Hz 超出 75–350")

    # 检查 2：有声帧占比 ≥ 60%
    voiced_ratio = f0_voiced.size / f0_all.size if f0_all.size else 0.0
    result["check2_voiced_ratio"] = voiced_ratio >= 0.60
    if not result["check2_voiced_ratio"]:
        result["notes"].append(f"有声帧仅 {voiced_ratio:.0%}（建议 voicing 阈值调到 0.55）")

    # 检查 3：jitter 不在地板/天花板
    pp = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 75, 500)
    jitter = parselmouth.praat.call(
        pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    result["check3_jitter"] = 0.01 < jitter < 5.0
    if not result["check3_jitter"]:
        result["notes"].append(f"jitter {jitter:.4f}% 处于地板/天花板")

    # 检查 4：停顿检测（仅对 15 秒以上片段）
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    duration = len(y) / sr
    intervals = librosa.effects.split(y, top_db=PAUSE_TOP_DB)
    n_pauses = max(0, len(intervals) - 1)
    if duration >= 15:
        result["check4_pauses"] = n_pauses >= 2
        if not result["check4_pauses"]:
            result["notes"].append(f"15s+ 片段仅检出 {n_pauses} 个停顿（建议 top_db 降到 25）")
    else:
        result["check4_pauses"] = True  # 短片段不适用

    # 检查 5：削波 + 音乐床
    clipping = float(np.mean(np.abs(y) > 0.99))
    music_ratio = music_to_speech_ratio(audio_path)
    result["check5_quality"] = clipping < 0.01 and music_ratio < 0.5
    if clipping >= 0.01:
        result["notes"].append(f"疑似削波（{clipping:.1%} 样本饱和）")
    if music_ratio >= 0.5:
        result["notes"].append(f"疑似音乐床污染（比值 {music_ratio:.2f}）")

    result["passed"] = all(
        result[k] for k in result if k.startswith("check"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="决策 5 声学试提取质量检查")
    parser.add_argument("--batch", required=True, help="音频目录（建议 20 段试样本）")
    args = parser.parse_args()

    wavs = sorted(Path(args.batch).rglob("*.wav"))
    if not wavs:
        log.error("目录下未找到 wav 文件：%s", args.batch)
        return

    passed = 0
    for wav in wavs:
        try:
            r = check_clip(wav)
        except Exception as exc:  # noqa: BLE001
            log.error("检查失败 %s：%s", wav.name, exc)
            continue
        status = "✓ 通过" if r["passed"] else "✗ 失败"
        print(f"{status}  {r['clip']}")
        for note in r["notes"]:
            print(f"        - {note}")
        passed += r["passed"]

    n = len(wavs)
    print(f"\n总计 {passed}/{n} 通过。", end=" ")
    if n >= 20 and passed < 18:
        print("失败 >2 段 —— 建议把 acoustics.py 的 PITCH_METHOD 改为 'cc' 后重跑。")
    else:
        print("达到决策 5 通过标准。" if passed / max(n, 1) >= 0.9 else "")


if __name__ == "__main__":
    main()
