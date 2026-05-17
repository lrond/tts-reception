"""Step 3 Task A：LLM 体裁四分类 + 决策 1 验证逻辑。

体裁：新闻财经 / 科普教育 / 叙事故事 / 娱乐生活（+ ambiguous）。
Prompt 逐字存于 classify/prompts/genre.txt（预注册中锁定）。

决策 1 验证门槛（主运行前必须通过）：
  从视频池随机抽 50 段 → 人工盲标 → 计算准确率 + 每类准确率 + Cohen's κ
  通过标准：总体准确率 ≥ 0.80 且 无单类 < 0.70 且 κ ≥ 0.75

失败决策树（三级）：
  0.70–0.80      → 2-pass 共识（温度 0.3 + 0.7，仅留一致）
  < 0.70 或类坍塌 → 0–5 维度评分制
  两者皆失败      → 四类合并为认知 / 情感 两类

用法：
    python classify/genre_classifier.py                       # 全量分类
    python classify/genre_classifier.py --validate labels.csv # 决策 1 验证
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import (DATA_PROCESSED, DATA_RAW, ROOT, get_logger,
                             read_csv, read_json, write_csv)
from common.llm_client import MiMoClient

log = get_logger("genre_classifier")

GENRES = ["新闻财经", "科普教育", "叙事故事", "娱乐生活"]
PROMPT = (ROOT / "classify" / "prompts" / "genre.txt").read_text(encoding="utf-8")


def classify_one(video: dict, client: MiMoClient,
                 temperature: float = 0.0) -> str:
    """对单段视频做体裁分类，返回类别名（或 'ambiguous'）。"""
    user = PROMPT.format(
        title=video.get("title", ""),
        description=video.get("description", ""),
        asr_transcript=video.get("asr_transcript", "（无转录）"),
        tags="、".join(video.get("tags", []) or []),
    )
    reply = client.chat("你是内容分类专家。", user, temperature=temperature).strip()
    for g in GENRES:
        if g in reply:
            return g
    return "ambiguous"


def classify_consensus(video: dict, client: MiMoClient) -> str | None:
    """2-pass 共识（失败决策树第一级）：温度 0.3 与 0.7 各跑一次。

    两次一致返回该类；不一致返回 None（进入人工裁决列表）。
    """
    a = classify_one(video, client, temperature=0.3)
    b = classify_one(video, client, temperature=0.7)
    return a if a == b else None


def classify_all(videos: list[dict]) -> list[dict]:
    """对全部视频分类，返回 [{video_id, genre}, ...]。"""
    client = MiMoClient()
    rows = []
    for i, v in enumerate(videos, 1):
        genre = classify_one(v, client)
        rows.append({"video_id": v["video_id"], "genre": genre})
        if i % 20 == 0:
            log.info("已分类 %d/%d", i, len(videos))
    return rows


# —— 决策 1：验证 ——
def validate(gold_csv: str) -> dict:
    """对照人工盲标计算准确率、每类准确率、加权 Cohen's κ。

    gold_csv 需含列：video_id, gold_genre, pred_genre。
    返回指标字典并打印 PASS/FAIL 与对应的失败决策树建议。
    """
    rows = read_csv(gold_csv)
    gold = [r["gold_genre"] for r in rows]
    pred = [r["pred_genre"] for r in rows]
    n = len(rows)

    overall = sum(g == p for g, p in zip(gold, pred)) / n
    per_class = {}
    for cls in GENRES:
        idx = [i for i, g in enumerate(gold) if g == cls]
        per_class[cls] = (
            sum(gold[i] == pred[i] for i in idx) / len(idx) if idx else None
        )
    kappa = _cohen_kappa(gold, pred)

    passed = (overall >= 0.80
              and all(v is None or v >= 0.70 for v in per_class.values())
              and kappa >= 0.75)

    log.info("总体准确率 = %.3f；κ = %.3f", overall, kappa)
    for cls, acc in per_class.items():
        log.info("  %s 准确率 = %s", cls, f"{acc:.3f}" if acc is not None else "无样本")

    if passed:
        log.info("决策 1 验证 PASS —— 可按原四分类继续主运行。")
    elif overall >= 0.70:
        log.warning("FAIL（0.70–0.80）→ 启用失败决策树第一级：2-pass 共识。")
    else:
        log.warning("FAIL（<0.70 或类坍塌）→ 第二级：0–5 维度评分制；"
                    "若再失败则四类合并为认知/情感 2 类。")

    return {"overall": overall, "per_class": per_class,
            "kappa": kappa, "passed": passed}


def _cohen_kappa(gold: list[str], pred: list[str]) -> float:
    """加权（此处为名义）Cohen's κ。"""
    labels = sorted(set(gold) | set(pred))
    n = len(gold)
    po = sum(g == p for g, p in zip(gold, pred)) / n
    pe = sum((gold.count(l) / n) * (pred.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM 体裁分类与决策 1 验证")
    parser.add_argument("--validate", metavar="GOLD_CSV",
                        help="对照人工盲标 CSV 计算准确率/κ")
    parser.add_argument("--videos", default=None,
                        help="视频元数据 JSON（默认合并 bilibili+youtube）")
    args = parser.parse_args()

    if args.validate:
        validate(args.validate)
        return

    videos: list[dict] = []
    for plat in ("bilibili", "youtube"):
        p = DATA_RAW / plat / "videos.json"
        if p.exists():
            videos += read_json(p)
    if not videos:
        log.error("未找到视频元数据 —— 请先运行 Step 1 爬取。")
        return

    rows = classify_all(videos)
    out = DATA_PROCESSED / "genre_labels.csv"
    write_csv(rows, out)
    log.info("已写入 %s（%d 段）", out, len(rows))


if __name__ == "__main__":
    main()
