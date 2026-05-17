"""Step 4 改进 #2：编码信度检验（双重编码 ICC + 操纵检验汇总）。

对 coded_reception.csv（第一次）与 coded_reception_double.csv（第二次独立运行）
中重叠的 comment_id，逐维度计算 ICC(2,1)。

通过标准（研究计划 Step 4）：每维度 ICC ≥ 0.6。
失败处理：ICC < 0.5 的维度降为探索性分析。

用法：
    python code/reliability.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import DATA_PROCESSED, get_logger, read_csv, read_json
from reception_coder import DIMENSIONS  # 同目录脚本，直接导入

log = get_logger("reliability")


def compute_icc(primary: list[dict], double: list[dict]) -> dict[str, float]:
    """对每个维度计算 ICC(2,1)。返回 {维度: icc}。

    优先用 pingouin（标准实现）；不可用时退化为简化的双评分者 ICC。
    """
    import pandas as pd

    p_map = {r["comment_id"]: r for r in primary}
    pairs = [(p_map[r["comment_id"]], r) for r in double
             if r["comment_id"] in p_map]
    if not pairs:
        log.error("两次编码无重叠 comment_id，无法计算 ICC。")
        return {}
    log.info("双重编码重叠样本：%d 条", len(pairs))

    iccs: dict[str, float] = {}
    for dim in DIMENSIONS:
        long_rows = []
        for i, (a, b) in enumerate(pairs):
            long_rows.append({"target": i, "rater": 1, "score": float(a[dim])})
            long_rows.append({"target": i, "rater": 2, "score": float(b[dim])})
        df = pd.DataFrame(long_rows)
        try:
            import pingouin as pg
            res = pg.intraclass_corr(data=df, targets="target",
                                     raters="rater", ratings="score")
            icc = float(res.loc[res["Type"] == "ICC2", "ICC"].iloc[0])
        except Exception:  # noqa: BLE001 — pingouin 不可用时退化
            icc = _simple_icc(pairs, dim)
        iccs[dim] = icc
    return iccs


def _simple_icc(pairs, dim) -> float:
    """简化双评分者一致性（皮尔逊近似），仅作 pingouin 不可用时兜底。"""
    import numpy as np
    a = np.array([float(x[0][dim]) for x in pairs])
    b = np.array([float(x[1][dim]) for x in pairs])
    if a.std() == 0 or b.std() == 0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def report(iccs: dict[str, float]) -> None:
    """打印逐维度 ICC 与降级建议。"""
    log.info("—— 逐维度 ICC ——")
    for dim, icc in iccs.items():
        if icc >= 0.6:
            tag = "✓ 通过"
        elif icc >= 0.5:
            tag = "⚠ 偏低（保留但谨慎）"
        else:
            tag = "✗ < 0.5 → 降为探索性分析"
        log.info("  %-16s ICC = %.3f  %s", dim, icc, tag)

    probe_path = DATA_PROCESSED / "coding_probes.json"
    if probe_path.exists():
        probes = read_json(probe_path)
        passed = sum(p["probe_pass"] for p in probes)
        log.info("操纵检验探针：%d/%d 通过", passed, len(probes))


def main() -> None:
    argparse.ArgumentParser(description="编码信度 ICC 检验").parse_args()
    primary_path = DATA_PROCESSED / "coded_reception.csv"
    double_path = DATA_PROCESSED / "coded_reception_double.csv"
    if not (primary_path.exists() and double_path.exists()):
        log.error("缺少编码文件 —— 请先运行 code/reception_coder.py --double 0.15。")
        return
    iccs = compute_icc(read_csv(primary_path), read_csv(double_path))
    report(iccs)


if __name__ == "__main__":
    main()
