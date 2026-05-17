"""Step 5：三层数据合并为分析数据集。

合并键：video_id（视频级）/ comment_id（评论级）。
分析单位：评论级，视频级特征广播复制到每行。

改进 #1：12 维声学特征 + 视频级协变量同时输出，供 CLMM 纳入。
改进 #3：保留 views 原值，供生存偏差分层比较。
改进 #7：输出 comment_likes / comment_likes_log，供加权稳健性检验。
改进 #8：将 upload_date (YYYYMMDD) 转为 upload_days（距参考日天数），
          供时间趋势交互项使用。

输入：acoustic_features.csv、genre_labels.csv、gender_labels.csv、
      coded_reception.csv、voice_comments.json、各平台 videos.json
输出：data/processed/analysis_dataset.csv

用法：
    python analyze/merge.py
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import (DATA_PROCESSED, DATA_RAW, get_logger, read_csv,
                             read_json, write_csv)

# Reference date for upload_days computation (#8 time trend)
_REF_DATE = date(2023, 1, 1)

log = get_logger("merge")

ACOUSTIC_COLS = ["f0_mean", "f0_std", "f0_range", "jitter", "shimmer", "hnr",
                 "speech_rate", "pause_count", "mean_pause_duration",
                 "pause_density", "rms_energy", "articulation_rate"]
DIMENSIONS = ["credibility", "professionalism", "warmth",
              "ai_ness", "eeriness", "engagement"]


def _safe_log(x: float) -> float:
    """log(x+1)，对计数型协变量做压缩。"""
    return math.log(max(float(x or 0), 0) + 1)


def _index(rows: list[dict], key: str = "video_id") -> dict[str, dict]:
    return {r[key]: r for r in rows}


def _upload_days(upload_date) -> float | None:
    """Convert YYYYMMDD (str or int) to days since _REF_DATE. Returns None if unparseable."""
    try:
        s = str(int(upload_date))
        d = date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return float((d - _REF_DATE).days)
    except Exception:  # noqa: BLE001
        return None


def build_dataset() -> list[dict]:
    """合并三层数据，返回评论级行列表。"""
    acoustic = _index(read_csv(DATA_PROCESSED / "acoustic_features.csv"))
    genre = _index(read_csv(DATA_PROCESSED / "genre_labels.csv"))
    gender = _index(read_csv(DATA_PROCESSED / "gender_labels.csv"))
    coded = read_csv(DATA_PROCESSED / "coded_reception.csv")

    # #7: index comment likes from voice_comments.json by comment_id
    comment_likes: dict[str, int] = {}
    vc_path = DATA_PROCESSED / "voice_comments.json"
    if vc_path.exists():
        for c in read_json(vc_path):
            cid = str(c.get("comment_id", ""))
            comment_likes[cid] = int(c.get("likes", 0) or 0)

    # 视频级协变量来自 videos.json
    videos: dict[str, dict] = {}
    for plat in ("bilibili", "youtube"):
        p = DATA_RAW / plat / "videos.json"
        if p.exists():
            for v in read_json(p):
                videos[v["video_id"]] = v

    rows: list[dict] = []
    skipped = 0
    for c in coded:
        vid = c["video_id"]
        if vid not in acoustic:
            skipped += 1
            continue
        meta = videos.get(vid, {})
        views = float(meta.get("views", 0) or 0)
        likes = float(meta.get("likes", 0) or 0)
        row: dict = {"comment_id": c["comment_id"], "video_id": vid}
        # 因变量：6 维感知评分
        for d in DIMENSIONS:
            row[d] = c.get(d)
        # 自变量：12 维声学特征
        for col in ACOUSTIC_COLS:
            row[col] = acoustic[vid].get(col)
        # 调节变量
        row["genre"] = genre.get(vid, {}).get("genre", "ambiguous")
        row["gender"] = gender.get(vid, {}).get("gender", "不明确")
        # 视频级协变量（改进 #1）
        row["platform"] = meta.get("platform", "unknown")
        row["views"] = views
        row["views_log"] = _safe_log(views)
        row["like_ratio"] = likes / views if views > 0 else 0.0
        row["creator_followers_log"] = _safe_log(meta.get("creator_followers", 0))
        raw_date = meta.get("upload_date", "")
        row["upload_date"] = raw_date
        # #8: numeric time variable (days since 2023-01-01)
        row["upload_days"] = _upload_days(raw_date)
        # #7: comment-level likes for weighted robustness check
        cid = str(c.get("comment_id", ""))
        cl = comment_likes.get(cid, 0)
        row["comment_likes"] = cl
        row["comment_likes_log"] = _safe_log(cl)
        rows.append(row)

    if skipped:
        log.warning("%d 条评论因缺声学特征被跳过", skipped)
    return rows


def main() -> None:
    argparse.ArgumentParser(description="合并三层数据为分析数据集").parse_args()
    try:
        rows = build_dataset()
    except FileNotFoundError as exc:
        log.error("缺少输入文件：%s —— 请先完成 Step 2–4。", exc)
        return
    out = DATA_PROCESSED / "analysis_dataset.csv"
    write_csv(rows, out)
    log.info("已写入 %s（%d 行评论级数据）", out, len(rows))


if __name__ == "__main__":
    main()
