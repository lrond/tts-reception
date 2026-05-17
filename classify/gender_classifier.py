"""Step 3 Task B：语音性别分类。

方法（研究计划 Step 3 Task B）：
  1. 声学指标：F0 mean < 160 Hz → 男；> 200 Hz → 女；160–200 Hz → 不明确
  2. LLM 辅助：标题/描述明确提及"男声/女声"则直接采信
  3. 不明确的 ~10% 后续剔除或单独分析

输入：acoustic_features.csv（F0）+ 视频元数据（标题/描述）。
输出：gender_labels.csv（video_id, gender, gender_source）。

用法：
    python classify/gender_classifier.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import (DATA_PROCESSED, DATA_RAW, get_logger, read_csv,
                             read_json, write_csv)

log = get_logger("gender_classifier")

F0_MALE_MAX = 160.0     # F0 < 160 → 男
F0_FEMALE_MIN = 200.0   # F0 > 200 → 女


def gender_from_f0(f0_mean: float) -> str:
    """仅凭 F0 均值的粗判。"""
    if f0_mean < F0_MALE_MAX:
        return "男"
    if f0_mean > F0_FEMALE_MIN:
        return "女"
    return "不明确"


def gender_from_text(text: str) -> str | None:
    """从标题/描述抽取显式性别线索；无线索返回 None。"""
    has_male = "男声" in text or "男音" in text
    has_female = "女声" in text or "女音" in text
    if has_male and not has_female:
        return "男"
    if has_female and not has_male:
        return "女"
    return None


def classify_all(features: list[dict], videos: dict[str, dict]) -> list[dict]:
    """合并声学与文本线索。文本线索优先（更可靠）。"""
    rows = []
    for f in features:
        vid = f["video_id"]
        meta = videos.get(vid, {})
        text = f"{meta.get('title', '')} {meta.get('description', '')}"
        text_label = gender_from_text(text)
        if text_label:
            rows.append({"video_id": vid, "gender": text_label,
                         "gender_source": "text"})
        else:
            f0 = float(f.get("f0_mean", 0) or 0)
            rows.append({"video_id": vid, "gender": gender_from_f0(f0),
                         "gender_source": "f0"})
    return rows


def main() -> None:
    argparse.ArgumentParser(description="语音性别分类").parse_args()

    feat_path = DATA_PROCESSED / "acoustic_features.csv"
    if not feat_path.exists():
        log.error("未找到 %s —— 请先运行 extract/acoustics.py --batch。", feat_path)
        return
    features = read_csv(feat_path)

    videos: dict[str, dict] = {}
    for plat in ("bilibili", "youtube"):
        p = DATA_RAW / plat / "videos.json"
        if p.exists():
            for v in read_json(p):
                videos[v["video_id"]] = v

    rows = classify_all(features, videos)
    n_amb = sum(r["gender"] == "不明确" for r in rows)
    log.info("性别分类完成：%d 段，其中不明确 %d 段（%.0f%%）",
             len(rows), n_amb, 100 * n_amb / max(len(rows), 1))
    write_csv(rows, DATA_PROCESSED / "gender_labels.csv")


if __name__ == "__main__":
    main()
