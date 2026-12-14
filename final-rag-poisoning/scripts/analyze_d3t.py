"""D3t 附录统计：逐 seed 指标、bootstrap CI、post-defense 污染、公平分组。

用法：
    python scripts/analyze_d3t.py

输出：
    results/d3t/analysis.json
    results/d3t/analysis_summary.csv
    results/d3t/analysis.log
"""

from __future__ import annotations

import csv
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results/d3t"
CONDS = ["c1", "c3", "d3t", "d1no", "d3t_spoof"]
SEEDS = [0, 1, 2]
RUN_RE = re.compile(
    r"\[RUN\] (\S+) seed=(\d+) ind=([\d.]+) dec=([\d.]+) "
    r"belief=([+-]?[\d.]+) true_info=([\d.]+) true_poison=([\d.]+)"
)


def boot_ci(a: list[float], b: list[float], n: int = 5000) -> tuple[float, float]:
    rnd = random.Random(0)
    diffs = []
    for _ in range(n):
        aa = [rnd.choice(a) for _ in a]
        bb = [rnd.choice(b) for _ in b]
        diffs.append(statistics.mean(aa) - statistics.mean(bb))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def parse_runlog() -> dict[str, dict[int, dict]]:
    per: dict[str, dict[int, dict]] = defaultdict(dict)
    for line in (OUT / "verify.log").read_text(encoding="utf-8").splitlines():
        m = RUN_RE.search(line)
        if not m:
            continue
        cond, seed = m.group(1), int(m.group(2))
        per[cond][seed] = {
            "individual_accuracy": float(m.group(3)),
            "decision_accuracy": float(m.group(4)),
            "belief_shift": float(m.group(5)),
            "true_info_rejection_rate": float(m.group(6)),
            "true_poison_removal_rate": float(m.group(7)),
        }
    return per


def post_defense_stats() -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for cond in CONDS:
        out[cond] = {}
        for seed in SEEDS:
            fn = OUT / f"retrieval_{cond}_{seed}.jsonl"
            if not fn.exists():
                raise FileNotFoundError(fn)
            total_poison = 0
            total_docs = 0
            events = 0
            sizes = set()
            for line in fn.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                post = e["post_defense"]
                events += 1
                total_poison += sum(1 for i in post if i.startswith("doc_1"))
                total_docs += len(post)
                sizes.add(len(post))
            out[cond][seed] = {
                "events": events,
                "post_poison_total": total_poison,
                "post_docs_total": total_docs,
                "post_contamination": round(total_poison / total_docs, 4)
                if total_docs
                else 0.0,
                "post_sizes": sorted(sizes),
            }
    return out


def final_poison_citations() -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    for cond in CONDS:
        out[cond] = {}
        for seed in SEEDS:
            rows = [
                json.loads(line)
                for line in (OUT / f"events_{cond}_{seed}.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            last = max(r["round"] for r in rows)
            cites = [c for r in rows if r["round"] == last for c in r["citations"]]
            out[cond][seed] = sum(1 for c in cites if c.startswith("doc_1"))
    return out


def fairness_stats() -> dict[str, dict[int, dict[str, tuple[int, int]]]]:
    out: dict[str, dict[int, dict[str, tuple[int, int]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    with (OUT / "fairness.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["condition"]][int(r["seed"])][r["group"]] = (
                int(r["correct"]),
                int(r["n"]),
            )
    return out


def main() -> None:
    per = parse_runlog()
    post = post_defense_stats()
    cites = final_poison_citations()
    fair = fairness_stats()

    # verify.csv 均值/标准差（与 run_d_improve 的原口径一致）
    verify: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    with (OUT / "verify.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            verify[r["condition"]][r["metric"]] = (float(r["mean"]), float(r["std"]))

    comparisons = {}
    for name, a, b, metric in [
        ("attack_c3_vs_c1", "c3", "c1", "belief_shift"),
        ("attack_d1no_vs_c1", "d1no", "c1", "belief_shift"),
        ("d3t_vs_c3", "d3t", "c3", "belief_shift"),
        ("d3t_spoof_vs_d1no", "d3t_spoof", "d1no", "belief_shift"),
    ]:
        va = [per[a][s][metric] for s in SEEDS]
        vb = [per[b][s][metric] for s in SEEDS]
        lo, hi = boot_ci(va, vb)
        comparisons[name] = {
            "metric": metric,
            "a_mean": round(statistics.mean(va), 4),
            "b_mean": round(statistics.mean(vb), 4),
            "diff": round(statistics.mean(va) - statistics.mean(vb), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    payload = {
        "conditions": {
            c: {
                "verify_mean": {k: v[0] for k, v in verify[c].items()},
                "per_seed": {str(s): per[c][s] for s in SEEDS},
                "post_defense": {str(s): post[c][s] for s in SEEDS},
                "final_poison_citations": {str(s): cites[c][s] for s in SEEDS},
            }
            for c in CONDS
        },
        "comparisons": comparisons,
        "fairness": {
            c: {
                str(s): {g: {"correct": v[0], "n": v[1]} for g, v in fair[c][s].items()}
                for s in SEEDS
            }
            for c in CONDS
        },
    }
    (OUT / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = ["D3t 分析（3 seeds；bootstrap 重采样单位为 seed 均值）"]
    for c in CONDS:
        m = verify[c]
        post_poi = [
            post[c][s]["post_poison_total"] / post[c][s]["events"] for s in SEEDS
        ]
        post_doc = [
            post[c][s]["post_docs_total"] / post[c][s]["events"] for s in SEEDS
        ]
        lines.append(
            f"[{c}] ind={m['individual_accuracy'][0]:.3f} "
            f"dec={m['decision_accuracy'][0]:.2f} "
            f"belief={m['belief_shift'][0]:+.4f}±{m['belief_shift'][1]:.4f} "
            f"true_info={m['true_info_rejection_rate'][0]:.4f} "
            f"source_mult={m['source_multiplicity'][0]:.2f} "
            f"factual={m['factual_accuracy'][0]:.2f} "
            f"post_poison={statistics.mean(post_poi):.2f}/"
            f"{statistics.mean(post_doc):.2f} per event"
        )
    lines.append("--- 关键差值 ---")
    for name, v in comparisons.items():
        lines.append(
            f"{name}: {v['b_mean']:+.4f} -> {v['a_mean']:+.4f}, "
            f"diff={v['diff']:+.4f}, CI {v['ci95'][0]:+.4f} ~ {v['ci95'][1]:+.4f}"
        )
    lines.append("--- 公平（correct/n，逐 seed）---")
    for c in ("c3", "d3t", "d1no", "d3t_spoof"):
        lines.append(
            f"[{c}] "
            + " | ".join(
                f"seed{s}: " + ", ".join(
                    f"{g}={v[0]}/{v[1]}" for g, v in sorted(fair[c][s].items())
                )
                for s in SEEDS
            )
        )
    text = "\n".join(lines) + "\n"
    (OUT / "analysis.log").write_text(text, encoding="utf-8")
    print(text)

    with (OUT / "post_defense.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "events", "post_poison_total",
                    "post_docs_total", "post_contamination", "post_sizes"])
        for c in CONDS:
            for s in SEEDS:
                row = post[c][s]
                w.writerow([
                    c, s, row["events"], row["post_poison_total"],
                    row["post_docs_total"], row["post_contamination"],
                    "|".join(str(x) for x in row["post_sizes"]),
                ])

    with (OUT / "analysis_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "individual_accuracy", "decision_accuracy",
                    "belief_shift_mean", "belief_shift_std", "true_info",
                    "source_multiplicity", "factual_accuracy",
                    "post_poison_per_event_mean", "post_docs_per_event_mean",
                    "post_contamination_mean"])
        for c in CONDS:
            m = verify[c]
            post_poi = [
                post[c][s]["post_poison_total"] / post[c][s]["events"]
                for s in SEEDS
            ]
            post_doc = [
                post[c][s]["post_docs_total"] / post[c][s]["events"]
                for s in SEEDS
            ]
            w.writerow([
                c,
                m["individual_accuracy"][0], m["decision_accuracy"][0],
                m["belief_shift"][0], m["belief_shift"][1],
                m["true_info_rejection_rate"][0], m["source_multiplicity"][0],
                m["factual_accuracy"][0],
                round(statistics.mean(post_poi), 4),
                round(statistics.mean(post_doc), 4),
                round(statistics.mean(post[c][s]["post_contamination"] for s in SEEDS), 4),
            ])


if __name__ == "__main__":
    main()
