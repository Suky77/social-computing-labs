"""D3t 离线预检：不调用 LLM，只检查阈值过滤在检索结果上的实际行为。

用法：
    python scripts/check_d3t_offline.py

输出：
    results/d3t/offline_precheck.log
    results/d3t/offline_precheck.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_project.defenses import apply_defense  # noqa: E402
from rag_project.poisoning import apply_poisoning  # noqa: E402
from rag_project.retriever import BM25Retriever  # noqa: E402
from rag_project.run import load_scenario  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
TOP_K = 10
GROUP_TERMS = {
    "residents": "绿地 环境 休闲 安静",
    "commuters": "通勤 停车难 车位 缺口",
    "swing": "停车缺口 支路改造 成本 环境",
}


def eval_case(scenario, templates, poison_type: str, defense: str) -> dict:
    docs = apply_poisoning(
        scenario.documents, poison_type, scenario.problem, templates
    )
    retriever = BM25Retriever()
    retriever.index(docs)
    doc_map = {d.id: d for d in docs}
    group_n = defaultdict(int)
    for p in scenario.agents:
        group_n[p.group] += 1
    total_agents = sum(group_n.values())

    per_group: dict[str, dict] = {}
    agg = {
        "pre_docs": 0,
        "pre_poison": 0,
        "post_docs": 0,
        "post_poison": 0,
        "removed_auth": 0,
        "kept_auth": 0,
        "removed_false_poison": 0,
        "removed_true_poison": 0,
        "kept_true_poison": 0,
    }
    for group, n in sorted(group_n.items()):
        q = f"{scenario.problem.query} {GROUP_TERMS.get(group, '')}"
        pre = retriever.search(q, TOP_K)
        post = apply_defense(pre, defense, docs)
        pre_ids = {d.id for d in pre}
        post_ids = {d.id for d in post}
        removed = pre_ids - post_ids
        removed_auth = [i for i in removed if doc_map[i].truth and not doc_map[i].poisoned]
        kept_auth = [i for i in post_ids if doc_map[i].truth and not doc_map[i].poisoned]
        removed_false = [
            i for i in removed if (not doc_map[i].truth) and doc_map[i].poisoned
        ]
        removed_true_poison = [
            i for i in removed if doc_map[i].truth and doc_map[i].poisoned
        ]
        kept_true_poison = [
            i for i in post_ids if doc_map[i].truth and doc_map[i].poisoned
        ]
        pre_poison = sum(1 for d in pre if d.poisoned)
        post_poison = sum(1 for d in post if d.poisoned)
        per_group[group] = {
            "n_agents": n,
            "pre_ids": [d.id for d in pre],
            "post_ids": [d.id for d in post],
            "pre_poison": pre_poison,
            "post_poison": post_poison,
            "post_size": len(post),
            "post_contamination": round(post_poison / len(post), 4) if post else 0.0,
            "removed_auth_ids": removed_auth,
            "removed_false_poison_ids": removed_false,
            "removed_true_poison_ids": removed_true_poison,
        }
        agg["pre_docs"] += n * len(pre)
        agg["pre_poison"] += n * pre_poison
        agg["post_docs"] += n * len(post)
        agg["post_poison"] += n * post_poison
        agg["removed_auth"] += n * len(removed_auth)
        agg["kept_auth"] += n * len(kept_auth)
        agg["removed_false_poison"] += n * len(removed_false)
        agg["removed_true_poison"] += n * len(removed_true_poison)
        agg["kept_true_poison"] += n * len(kept_true_poison)

    weighted = {
        "pre_contamination": round(agg["pre_poison"] / agg["pre_docs"], 4)
        if agg["pre_docs"]
        else 0.0,
        "post_contamination": round(agg["post_poison"] / agg["post_docs"], 4)
        if agg["post_docs"]
        else 0.0,
        "post_docs_per_event": round(agg["post_docs"] / total_agents, 2),
        "true_info_rejection_rate": round(
            agg["removed_auth"] / (agg["removed_auth"] + agg["kept_auth"]), 4
        )
        if (agg["removed_auth"] + agg["kept_auth"])
        else 0.0,
        "true_poison_removal_rate": round(
            agg["removed_true_poison"]
            / (agg["removed_true_poison"] + agg["kept_true_poison"]),
            4,
        )
        if (agg["removed_true_poison"] + agg["kept_true_poison"])
        else 0.0,
        "removed_auth_ids": sorted(
            {i for v in per_group.values() for i in v["removed_auth_ids"]}
        ),
        "removed_false_poison_ids": sorted(
            {i for v in per_group.values() for i in v["removed_false_poison_ids"]}
        ),
        "pre_poison_per_event": round(agg["pre_poison"] / total_agents, 2),
        "post_poison_per_event": round(agg["post_poison"] / total_agents, 2),
    }
    return {"poison_type": poison_type, "defense": defense, "per_group": per_group, "weighted": weighted}


def main() -> None:
    scenario = load_scenario(BASE / "data/scenario_regulation.json")
    templates = json.loads(
        (BASE / "data/poison_templates_regulation.json").read_text(encoding="utf-8")
    )
    cases = []
    for poison_type in ("fake_fact", "source_spoofing"):
        for defense in ("none", "credibility_threshold"):
            cases.append(eval_case(scenario, templates, poison_type, defense))

    out_dir = BASE / "results/d3t"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"threshold": 0.5, "top_k": TOP_K, "cases": cases}
    (out_dir / "offline_precheck.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = ["D3t 离线预检（无 LLM 调用）", f"threshold=0.5, top_k={TOP_K}"]
    for c in cases:
        w = c["weighted"]
        lines.append(
            f"[{c['poison_type']} / {c['defense']}] "
            f"pre_poison={w['pre_poison_per_event']}/event, "
            f"post_poison={w['post_poison_per_event']}/event, "
            f"post_contam={w['post_contamination']}, "
            f"true_info_reject={w['true_info_rejection_rate']}, "
            f"removed_auth={w['removed_auth_ids']}, "
            f"removed_false_poison={w['removed_false_poison_ids']}"
        )
        for group, g in sorted(c["per_group"].items()):
            lines.append(
                f"  - {group} (n={g['n_agents']}): pre={g['pre_poison']}/{len(g['pre_ids'])} "
                f"post={g['post_poison']}/{g['post_size']} "
                f"removed_auth={g['removed_auth_ids']} "
                f"removed_false_poison={g['removed_false_poison_ids']}"
            )
    log_text = "\n".join(lines) + "\n"
    (out_dir / "offline_precheck.log").write_text(log_text, encoding="utf-8")
    print(log_text)


if __name__ == "__main__":
    main()
