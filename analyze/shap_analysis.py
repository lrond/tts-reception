"""Step 5 分析 1–2：Random Forest + SHAP。

对每个感知维度训练 RF 回归，用 SHAP 解释：
  - summary plot：特征重要性排序（分析目标 1）
  - interaction values：体裁 × 声学交互，效价反转证据（分析目标 2，H1）

改进 #1：12 维声学特征 + 视频级协变量同时纳入模型。
改进 #3：--stratify 模式按播放量切高/低子样本，分层比较 SHAP 模式。
改进 #7：--weighted 模式以 log(comment_likes+1) 为样本权重的稳健性检验。
改进 #8：upload_days 纳入特征矩阵，捕捉时间趋势。

用法：
    python analyze/shap_analysis.py
    python analyze/shap_analysis.py --stratify   # 生存偏差对照
    python analyze/shap_analysis.py --weighted    # 点赞加权稳健性
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import DATA_PROCESSED, RESULTS, get_logger

log = get_logger("shap_analysis")

ACOUSTIC_COLS = ["f0_mean", "f0_std", "f0_range", "jitter", "shimmer", "hnr",
                 "speech_rate", "pause_count", "mean_pause_duration",
                 "pause_density", "rms_energy", "articulation_rate"]
COVARIATES = ["views_log", "like_ratio", "creator_followers_log",
              "upload_days"]   # upload_days added for #8 time trend
DIMENSIONS = ["credibility", "professionalism", "warmth",
              "ai_ness", "eeriness", "engagement"]


def _load():
    import pandas as pd
    path = DATA_PROCESSED / "analysis_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _features(df):
    """构造模型特征矩阵：声学 + 协变量 + 体裁独热。"""
    import pandas as pd
    feats = ACOUSTIC_COLS + COVARIATES
    X = df[feats].copy()
    genre_dummies = pd.get_dummies(df["genre"], prefix="genre")
    return pd.concat([X, genre_dummies], axis=1).fillna(0)


def fit_and_explain(df, label: str, weighted: bool = False) -> None:
    """对每个感知维度训练 RF 并生成 SHAP summary plot。

    weighted=True 时以 log(comment_likes+1) 为样本权重（改进 #7 稳健性）。
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import shap
    from sklearn.ensemble import RandomForestRegressor

    RESULTS.mkdir(parents=True, exist_ok=True)
    X = _features(df)
    sample_weight = (np.log1p(df["comment_likes"].fillna(0).astype(float).values)
                     if weighted else None)
    for dim in DIMENSIONS:
        y = df[dim].astype(float)
        rf = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
        rf.fit(X, y, sample_weight=sample_weight)
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X)

        plt.figure()
        shap.summary_plot(shap_values, X, show=False, max_display=15)
        out = RESULTS / f"shap_summary_{dim}_{label}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        log.info("已保存 %s", out)


def main() -> None:
    parser = argparse.ArgumentParser(description="RF + SHAP 分析")
    parser.add_argument("--stratify", action="store_true",
                        help="按播放量切高/低子样本分层比较（改进 #3）")
    parser.add_argument("--weighted", action="store_true",
                        help="以 log(comment_likes+1) 为样本权重（改进 #7 稳健性）")
    args = parser.parse_args()

    try:
        df = _load()
    except FileNotFoundError as exc:
        log.error("未找到 %s —— 请先运行 analyze/merge.py。", exc)
        return

    if args.stratify:
        median = df["views"].median()
        fit_and_explain(df[df["views"] <= median], "low_views",
                        weighted=args.weighted)
        fit_and_explain(df[df["views"] > median], "high_views",
                        weighted=args.weighted)
        log.info("分层完成：对比 results/ 下 low_views 与 high_views 的 SHAP 模式。")
    else:
        label = "weighted" if args.weighted else "all"
        fit_and_explain(df, label, weighted=args.weighted)
        if args.weighted:
            log.info("点赞加权稳健性检验完成 —— 对比 shap_summary_*_weighted.png 与 *_all.png。")


if __name__ == "__main__":
    main()
