"""决策 2：视频级功效模拟。

检验 acoustic × genre 交互的有效样本量是**视频数**（N=280–360），
不是评论数。本脚本用蒙特卡洛模拟估计 CLMM 交互项的检验功效。

参数（研究计划决策 2 的保守假设）：
  between_video_sd = 0.6   同一 cell 内视频间评分 SD
  within_video_sd  = 0.9   同一视频内评论间评分 SD
  true_interaction_beta = 0.15  小到中等效应
  alpha = 0.05

决策规则：
  功效 ≥ 0.70           → 按 280 段继续
  功效 < 0.70           → 扩展至 360 段
  360 段仍 < 0.70       → 合并为 2×2

本脚本**无需任何凭证**，用合成数据独立运行，是管线的数值自检入口。

用法：
    python analyze/power_simulation.py
    python analyze/power_simulation.py --videos 360 --sims 2000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.io_utils import get_logger

log = get_logger("power_simulation")


def simulate_power(n_videos: int, n_genres: int = 3, n_gender: int = 2,
                   comments_per_video: int = 10,
                   between_video_sd: float = 0.6,
                   within_video_sd: float = 0.9,
                   true_beta: float = 0.15,
                   alpha: float = 0.05, n_sims: int = 1000,
                   seed: int = 42) -> float:
    """蒙特卡洛模拟 acoustic × genre 交互项的检验功效。

    每次模拟生成一个评论级数据集，拟合带交互项的 OLS（CLMM 的线性近似），
    返回 n_sims 次中交互项 p < alpha 的比例。
    """
    rng = np.random.default_rng(seed)
    cells = n_genres * n_gender
    per_cell = max(1, n_videos // cells)

    hits = 0
    for _ in range(n_sims):
        acoustic, genre_is_news, video_re, y, vid_ids = [], [], [], [], []
        vid = 0
        for g in range(n_genres):
            for _gen in range(n_gender):
                for _v in range(per_cell):
                    re = rng.normal(0, between_video_sd)  # 视频随机截距
                    x = rng.normal(0, 1)                  # 标准化声学特征
                    is_news = 1.0 if g == 0 else 0.0
                    for _c in range(comments_per_video):
                        # 交互效应仅在新闻体裁出现
                        mu = 0.1 * x + true_beta * x * is_news + re
                        acoustic.append(x)
                        genre_is_news.append(is_news)
                        video_re.append(vid)
                        vid_ids.append(vid)
                        y.append(mu + rng.normal(0, within_video_sd))
                    vid += 1

        X = np.column_stack([
            np.ones(len(y)),
            np.array(acoustic),
            np.array(genre_is_news),
            np.array(acoustic) * np.array(genre_is_news),  # 交互项
        ])
        yv = np.array(y)
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta
        dof = len(yv) - X.shape[1]
        sigma2 = resid @ resid / dof
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se_inter = np.sqrt(cov[3, 3])
        t = beta[3] / se_inter
        # 双侧 p：正态近似（大样本）
        p = 2 * (1 - _norm_cdf(abs(t)))
        hits += p < alpha

    return hits / n_sims


def _norm_cdf(x: float) -> float:
    """标准正态 CDF。"""
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def main() -> None:
    parser = argparse.ArgumentParser(description="决策 2 视频级功效模拟")
    parser.add_argument("--videos", type=int, default=280)
    parser.add_argument("--sims", type=int, default=1000)
    args = parser.parse_args()

    log.info("模拟中：N=%d 视频，%d 次重复 ...", args.videos, args.sims)
    power = simulate_power(args.videos, n_sims=args.sims)
    log.info("估计功效 = %.3f", power)

    if power >= 0.70:
        log.info("决策 2：功效充足 → 按 %d 段视频继续。", args.videos)
    elif args.videos < 360:
        log.warning("决策 2：功效不足 → 扩展至 360 段后重跑本脚本。")
    else:
        log.warning("决策 2：360 段仍不足 → 合并为 2×2（认知/情感 × 男/女）。")

    print(f"\n功效估计：{power:.3f}（N={args.videos}）")


if __name__ == "__main__":
    main()
