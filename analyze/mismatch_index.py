"""Step 5 分析 5：韵律不一致指数（H4 韵律不一致恐怖谷）。

Mismatch Index = |z(1 - jitter) - z(1 - CV(pause_durations))|
  1 - jitter           ：F0 自然度（越低越自然）
  1 - CV(pause_durations)：停顿规律性（越低越规律）
Mismatch 越大 → 特征间不一致越强 → 预测 eeriness 越高。

注：CV(pause_durations) 需逐视频的停顿时长序列；acoustic_features.csv
仅存 mean_pause_duration。本脚本以 pause 相关列做近似 CV，
若后续保存逐停顿序列可替换为精确值（见下方 TODO）。

输出：在 analysis_dataset.csv 基础上增列 mismatch_index，
另存 analysis_dataset_with_mismatch.csv + mismatch_scatter.png。

用法：
    python analyze/mismatch_index.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import DATA_PROCESSED, RESULTS, get_logger

log = get_logger("mismatch_index")


def _zscore(series):
    import numpy as np
    s = series.astype(float)
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def compute_mismatch(df):
    """在视频级计算 mismatch index，再广播回评论级。"""
    import numpy as np

    video = df.drop_duplicates("video_id").set_index("video_id")
    jitter_nat = 1 - _zscore(video["jitter"])
    # TODO：精确 CV 需逐停顿时长序列；当前用 mean_pause_duration 与
    # pause_count 的比值做规律性近似 —— 保存逐停顿序列后替换此处。
    pause_cv_proxy = video["mean_pause_duration"] / (
        video["pause_count"].replace(0, np.nan))
    pause_reg = 1 - _zscore(pause_cv_proxy.fillna(pause_cv_proxy.mean()))

    mismatch = (_zscore(jitter_nat) - _zscore(pause_reg)).abs()
    return df["video_id"].map(mismatch.to_dict())


def main() -> None:
    argparse.ArgumentParser(description="H4 韵律不一致指数").parse_args()
    import pandas as pd

    path = DATA_PROCESSED / "analysis_dataset.csv"
    if not path.exists():
        log.error("未找到 %s —— 请先运行 analyze/merge.py。", path)
        return
    df = pd.read_csv(path)
    df["mismatch_index"] = compute_mismatch(df)

    out_csv = DATA_PROCESSED / "analysis_dataset_with_mismatch.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    log.info("已写入 %s", out_csv)

    # H4 证据图：mismatch vs eeriness 散点
    import matplotlib.pyplot as plt
    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.scatter(df["mismatch_index"], df["eeriness"], alpha=0.3, s=12)
    plt.xlabel("Mismatch Index")
    plt.ylabel("Eeriness (0-5)")
    plt.title("H4: 韵律不一致 → 诡异感")
    out_png = RESULTS / "mismatch_scatter.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("已保存 %s", out_png)


if __name__ == "__main__":
    main()
