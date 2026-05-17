"""Step 6：核心图表生成。

生成研究计划 Step 6 表格中的图表（SHAP summary 由 shap_analysis.py
单独产出，mismatch 散点由 mismatch_index.py 产出，本文件补其余）：
  图 1  效价反转热图（Hero figure）——  行=声学特征，列=感知维度，面板=体裁
  图 5  性别分层箱线图
  图 6  对齐计分卡雷达图（每体裁最优声学配置）
  图 7  平台对比图

中文字体：若系统缺中文字体，标签会显示方框 —— 在 _setup_font 中
按平台指定字体。

用法：
    python analyze/visualizations/plots.py            # 全部图
    python analyze/visualizations/plots.py --only heatmap
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io_utils import DATA_PROCESSED, RESULTS, get_logger

log = get_logger("plots")

ACOUSTIC_COLS = ["f0_mean", "f0_std", "f0_range", "jitter", "shimmer", "hnr",
                 "speech_rate", "pause_count", "mean_pause_duration",
                 "pause_density", "rms_energy", "articulation_rate"]
DIMENSIONS = ["credibility", "professionalism", "warmth",
              "ai_ness", "eeriness", "engagement"]


def _setup_font() -> None:
    """配置 matplotlib 中文字体，避免标签变方框。"""
    import matplotlib
    for font in ["PingFang SC", "Heiti SC", "STHeiti", "SimHei",
                 "Microsoft YaHei", "Noto Sans CJK SC"]:
        try:
            matplotlib.rcParams["font.sans-serif"] = [font]
            break
        except Exception:  # noqa: BLE001
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False


def _load():
    import pandas as pd
    path = DATA_PROCESSED / "analysis_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def heatmap_valence_reversal(df) -> None:
    """图 1：体裁条件化效价反转热图（Hero figure）。

    每个体裁一个面板，单元格 = 声学特征与感知维度的 Spearman 相关。
    同一特征行在不同面板间符号反转即为 H1 证据。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    genres = [g for g in df["genre"].dropna().unique() if g != "ambiguous"]
    fig, axes = plt.subplots(1, len(genres), figsize=(5 * len(genres), 6),
                             squeeze=False)
    for ax, genre in zip(axes[0], genres):
        sub = df[df["genre"] == genre]
        mat = np.zeros((len(ACOUSTIC_COLS), len(DIMENSIONS)))
        for i, a in enumerate(ACOUSTIC_COLS):
            for j, d in enumerate(DIMENSIONS):
                mat[i, j] = sub[a].corr(sub[d], method="spearman")
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(DIMENSIONS)))
        ax.set_xticklabels(DIMENSIONS, rotation=45, ha="right")
        ax.set_yticks(range(len(ACOUSTIC_COLS)))
        ax.set_yticklabels(ACOUSTIC_COLS)
        ax.set_title(genre)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, label="Spearman ρ")
    fig.suptitle("图 1：体裁条件化声学—感知效价反转热图")
    out = RESULTS / "valence_reversal_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("已保存 %s", out)


def boxplot_gender(df) -> None:
    """图 5：性别分层箱线图 —— 各感知维度按男声/女声分布。"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, dim in zip(axes.flat, DIMENSIONS):
        data = [df[df["gender"] == g][dim].dropna()
                for g in ["男", "女"]]
        ax.boxplot(data, labels=["男声", "女声"])
        ax.set_title(dim)
    fig.suptitle("图 5：性别分层感知评分箱线图")
    out = RESULTS / "gender_stratified_boxplots.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("已保存 %s", out)


def radar_scorecard(df) -> None:
    """图 6：对齐计分卡雷达图 —— 每体裁的平均声学配置（标准化）。"""
    import matplotlib.pyplot as plt
    import numpy as np

    genres = [g for g in df["genre"].dropna().unique() if g != "ambiguous"]
    norm = df[ACOUSTIC_COLS].apply(
        lambda c: (c - c.mean()) / c.std() if c.std() else c * 0)
    norm["genre"] = df["genre"].values

    angles = np.linspace(0, 2 * np.pi, len(ACOUSTIC_COLS), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])
    fig, ax = plt.subplots(subplot_kw={"polar": True}, figsize=(8, 8))
    for genre in genres:
        vals = norm[norm["genre"] == genre][ACOUSTIC_COLS].mean().values
        vals = np.concatenate([vals, vals[:1]])
        ax.plot(angles, vals, label=genre)
        ax.fill(angles, vals, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(ACOUSTIC_COLS, fontsize=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.set_title("图 6：文化韵律对齐计分卡（各体裁平均声学配置）")
    out = RESULTS / "scorecard_radar.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("已保存 %s", out)


def platform_comparison(df) -> None:
    """图 7：Bilibili vs YouTube 各感知维度均值对比。"""
    import matplotlib.pyplot as plt
    import numpy as np

    platforms = list(df["platform"].dropna().unique())
    x = np.arange(len(DIMENSIONS))
    width = 0.8 / max(len(platforms), 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, plat in enumerate(platforms):
        means = [df[df["platform"] == plat][d].mean() for d in DIMENSIONS]
        ax.bar(x + i * width, means, width, label=plat)
    ax.set_xticks(x + width * (len(platforms) - 1) / 2)
    ax.set_xticklabels(DIMENSIONS, rotation=45, ha="right")
    ax.set_ylabel("平均评分 (0-5)")
    ax.legend()
    ax.set_title("图 7：平台对比（鲁棒性检验）")
    out = RESULTS / "platform_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("已保存 %s", out)


PLOTS = {
    "heatmap": heatmap_valence_reversal,
    "gender": boxplot_gender,
    "scorecard": radar_scorecard,
    "platform": platform_comparison,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6 核心图表生成")
    parser.add_argument("--only", choices=list(PLOTS), help="仅生成指定图")
    args = parser.parse_args()

    try:
        df = _load()
    except FileNotFoundError as exc:
        log.error("未找到 %s —— 请先运行 analyze/merge.py。", exc)
        return

    _setup_font()
    RESULTS.mkdir(parents=True, exist_ok=True)
    targets = [args.only] if args.only else list(PLOTS)
    for name in targets:
        try:
            PLOTS[name](df)
        except Exception as exc:  # noqa: BLE001
            log.error("生成图 %s 失败：%s", name, exc)


if __name__ == "__main__":
    main()
