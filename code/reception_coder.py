"""Step 4：6 维感知维度 LLM 编码。

6 维（各 0–5 有序量表）：
  可信度 credibility、专业度 professionalism、亲和力 warmth、
  AI 感 ai_ness、诡异感 eeriness、收听意愿 engagement。
Prompt 逐字存于 code/prompts/coding.txt。

改进 #2（编码信度）：支持注入"操纵检验探针" —— 已知极性的评论，
检查 LLM 是否给出预期极端分数。探针结果与正式数据分开存放。

用法：
    python code/reception_coder.py                  # 编码全部语音评论
    python code/reception_coder.py --double 0.15    # 额外对 15% 做双重编码
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import (DATA_PROCESSED, ROOT, get_logger, read_json,
                             write_csv, write_json)
from common.llm_client import MiMoClient

log = get_logger("reception_coder")

DIMENSIONS = ["credibility", "professionalism", "warmth",
              "ai_ness", "eeriness", "engagement"]
PROMPT = (ROOT / "code" / "prompts" / "coding.txt").read_text(encoding="utf-8")

# 操纵检验探针：已知极性的评论 → 期望极端分数（改进 #2）
PROBES = [
    {"text": "这声音比真人主播还专业，完全可信。", "expect_high": ["credibility", "professionalism"]},
    {"text": "一听就是机器念稿，冷冰冰毫无感情。", "expect_high": ["ai_ness"]},
    {"text": "听着毛骨悚然，浑身不舒服，赶紧关掉。", "expect_high": ["eeriness"]},
]


def code_one(comment: dict, client: MiMoClient,
             temperature: float = 0.0) -> dict:
    """对单条评论做 6 维编码，返回含各维度分数与 rationale 的字典。"""
    user = PROMPT.format(comment_text=comment.get("text", ""),
                         likes=comment.get("likes", 0))
    obj = client.chat_json("你是语音感知评估专家。", user,
                           temperature=temperature)
    row = {"comment_id": comment.get("comment_id"),
           "video_id": comment.get("video_id")}
    for d in DIMENSIONS:
        row[d] = int(obj.get(d, 0))
    row["rationale"] = obj.get("rationale", "")
    return row


def run_probes(client: MiMoClient) -> list[dict]:
    """操纵检验：编码已知极性评论，标记是否给出预期高分（≥4）。"""
    results = []
    for p in PROBES:
        row = code_one({"text": p["text"]}, client)
        ok = all(row[d] >= 4 for d in p["expect_high"])
        results.append({**row, "expect_high": p["expect_high"], "probe_pass": ok})
        log.info("操纵检验 [%s]：%s", "通过" if ok else "未通过", p["text"][:20])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="6 维感知编码")
    parser.add_argument("--double", type=float, default=0.0, metavar="FRAC",
                        help="额外双重编码的比例（如 0.15），供 reliability.py 算 ICC")
    args = parser.parse_args()

    in_path = DATA_PROCESSED / "voice_comments.json"
    if not in_path.exists():
        log.error("未找到 %s —— 请先运行 classify/comment_filter.py。", in_path)
        return
    comments = read_json(in_path)
    client = MiMoClient()

    # 操纵检验探针先行（改进 #2）
    write_json(run_probes(client), DATA_PROCESSED / "coding_probes.json")

    rows = []
    for i, c in enumerate(comments, 1):
        try:
            rows.append(code_one(c, client))
        except Exception as exc:  # noqa: BLE001
            log.error("编码失败（评论 %s）：%s", c.get("comment_id"), exc)
        if i % 100 == 0:
            log.info("已编码 %d/%d", i, len(comments))
    write_csv(rows, DATA_PROCESSED / "coded_reception.csv")
    log.info("主编码完成：%d 条", len(rows))

    # 双重编码：随机抽 FRAC 比例，第二次独立运行（温度略升以求独立）
    if args.double > 0:
        k = max(1, int(len(comments) * args.double))
        sample = random.sample(comments, k)
        dbl = []
        for c in sample:
            try:
                dbl.append(code_one(c, client, temperature=0.5))
            except Exception as exc:  # noqa: BLE001
                log.error("双重编码失败：%s", exc)
        write_csv(dbl, DATA_PROCESSED / "coded_reception_double.csv")
        log.info("双重编码完成：%d 条 → 运行 code/reliability.py 计算 ICC", len(dbl))


if __name__ == "__main__":
    main()
