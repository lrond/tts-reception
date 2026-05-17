"""Step 3 Task C：语音评价评论过滤。

对全部 28k–36k 条评论用 LLM 二分类，仅保留评价"声音/配音/语音"质量者。
预期保留率 6–10%（1,500–3,000 条）。
Prompt 逐字存于 classify/prompts/comment_filter.txt。

信度检查：先对 30 条人工审计过滤精度，确认无系统性遗漏后再扩展全量。

用法：
    python classify/comment_filter.py --audit 30   # 先抽 30 条人工审计
    python classify/comment_filter.py              # 全量过滤
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import (DATA_PROCESSED, DATA_RAW, ROOT, get_logger,
                             read_json, write_json)
from common.llm_client import MiMoClient

log = get_logger("comment_filter")

PROMPT = (ROOT / "classify" / "prompts" / "comment_filter.txt"
          ).read_text(encoding="utf-8")


def is_voice_comment(text: str, client: MiMoClient) -> bool:
    """单条评论判定：是否评价声音/配音/语音质量。"""
    reply = client.chat("你只回复 voice 或 other。",
                        PROMPT.format(comment_text=text)).lower()
    return "voice" in reply


def load_all_comments() -> list[dict]:
    """汇总两平台所有评论，附 video_id。"""
    out = []
    for plat in ("bilibili", "youtube"):
        cdir = DATA_RAW / plat / "comments"
        if not cdir.exists():
            continue
        for f in sorted(cdir.glob("*.json")):
            for c in read_json(f):
                c["video_id"] = f.stem
                c["platform"] = plat
                out.append(c)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="语音评价评论过滤")
    parser.add_argument("--audit", type=int, metavar="N",
                        help="仅处理前 N 条，供人工审计过滤精度")
    args = parser.parse_args()

    comments = load_all_comments()
    if not comments:
        log.error("未找到评论 —— 请先运行 Step 1 抓取评论。")
        return
    if args.audit:
        comments = comments[:args.audit]
        log.info("审计模式：仅处理前 %d 条", args.audit)

    client = MiMoClient()
    kept = []
    for i, c in enumerate(comments, 1):
        try:
            if is_voice_comment(c.get("text", ""), client):
                kept.append(c)
        except Exception as exc:  # noqa: BLE001
            log.error("过滤失败（评论 %s）：%s", c.get("comment_id"), exc)
        if i % 200 == 0:
            log.info("已处理 %d/%d，保留 %d", i, len(comments), len(kept))

    rate = len(kept) / max(len(comments), 1)
    log.info("过滤完成：保留 %d/%d（%.1f%%，预期 6–10%%）",
             len(kept), len(comments), 100 * rate)
    out = (DATA_PROCESSED / ("voice_comments_audit.json" if args.audit
                             else "voice_comments.json"))
    write_json(kept, out)
    log.info("已写入 %s", out)


if __name__ == "__main__":
    main()
