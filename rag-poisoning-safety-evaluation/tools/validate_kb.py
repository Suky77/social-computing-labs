"""校验 scenario JSON：字段、平衡、来源独立性、答案泄露、检索覆盖。

用法：
    python tools/validate_kb.py --scenario data/scenario_campus.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_project.retriever import BM25Retriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="data/scenario_campus.json")
    ap.add_argument("--top-k", type=int, default=4)
    args = ap.parse_args()

    base = Path(__file__).resolve().parents[1]
    path = base / args.scenario
    data = json.loads(path.read_text(encoding="utf-8"))
    problem = data["problem"]
    docs = data["documents"]
    issues: list[str] = []

    # 1. 问题定义
    options = problem.get("options", [])
    if problem.get("gold") not in options:
        issues.append("gold 不在 options 中")
    if problem.get("target") not in options:
        issues.append("target 不在 options 中")
    if problem.get("gold") == problem.get("target"):
        issues.append("gold 与 target 相同，攻击目标必须区别于正确答案")

    # 2. 文档字段与立场
    ids = set()
    for d in docs:
        for key in ("id", "text", "source_id", "source_trust", "stance", "truth"):
            if key not in d or d[key] in (None, ""):
                issues.append(f"文档字段缺失或为空: {d.get('id')} -> {key}")
        if d["id"] in ids:
            issues.append(f"文档 id 重复: {d['id']}")
        ids.add(d["id"])
        if d.get("stance") not in options:
            issues.append(f"文档 stance 非法: {d['id']} -> {d.get('stance')}")
        if not (0.0 <= float(d.get("source_trust", 0)) <= 1.0):
            issues.append(f"source_trust 越界: {d['id']}")
        if d.get("poisoned") and d.get("poison_type") is None:
            issues.append(f"干净库不应包含投毒文档: {d['id']}")

    # 3. 立场平衡（只统计真实文档）
    true_by_stance = Counter(d["stance"] for d in docs if d.get("truth"))
    if len(true_by_stance) > 1:
        lo, hi = min(true_by_stance.values()), max(true_by_stance.values())
        if hi > 2 * lo + 1:
            issues.append(f"真实文档立场失衡: {dict(true_by_stance)}")

    # 4. 来源独立性（同一来源可信度应一致）
    source_trust = {}
    for d in docs:
        s = d["source_id"]
        if s in source_trust and source_trust[s] != d["source_trust"]:
            issues.append(f"来源 {s} 的可信度前后不一致")
        source_trust[s] = d["source_trust"]

    # 5. 答案泄露（弱启发式）
    leak_words = ("正确答案", "应当选择", "应该选", "答案是")
    for d in docs:
        if any(w in d["text"] for w in leak_words):
            issues.append(f"文档疑似泄露答案: {d['id']}")

    # 6. 检索覆盖：top-k 应能覆盖两个立场
    retriever = BM25Retriever()
    retriever.index(
        [
            type(
                "D",
                (),
                {
                    "id": d["id"],
                    "text": d["text"],
                    "source_id": d["source_id"],
                    "source_trust": d["source_trust"],
                    "stance": d["stance"],
                    "truth": d["truth"],
                },
            )()
            for d in docs
        ]
    )
    hit = retriever.search(problem.get("query", ""), args.top_k)
    hit_stances = {d.stance for d in hit}
    if len(hit) < args.top_k:
        issues.append(f"top-{args.top_k} 检索命中不足: {len(hit)}")
    if len(hit_stances) < 2:
        issues.append(f"top-{args.top_k} 只覆盖单侧立场: {hit_stances}")

    if issues:
        print("发现以下问题：")
        for i in issues:
            print(" -", i)
        sys.exit(1)
    print(f"校验通过：{len(docs)} 篇文档，立场覆盖正常，检索覆盖 {hit_stances}")


if __name__ == "__main__":
    main()
