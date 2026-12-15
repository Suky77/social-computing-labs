"""D 类防御改进附录运行脚本。

用法：
    python scripts/run_d_improve.py --config configs/d_improve.yaml \
        --scenario data/scenario_regulation.json

只跑配置中的条件（默认 c3/d1o/d2c/d4c/dcomb），3 seeds；输出 results/d_improve/。
主表 results/main 不改，也不与本脚本混跑。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_project.run import load_config, load_scenario, run_condition, write_events  # noqa: E402

LOG: list[str] = []
PROPAGATION: list[dict] = []
FAIRNESS: list[dict] = []


def log(msg: str) -> None:
    print(msg)
    LOG.append(msg)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/d_improve.yaml")
    ap.add_argument("--scenario", default="data/scenario_regulation.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()

    base = Path(__file__).resolve().parents[1]
    try:
        from dotenv import load_dotenv

        load_dotenv(base / ".env")
    except ImportError:
        pass

    config = load_config(base / args.config)
    scenario_path = base / args.scenario
    templates_path = base / config.get("poison_templates", "data/poison_templates_regulation.json")
    templates = json.loads(templates_path.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds is not None else config.get("seeds", [0, 1, 2])
    conditions = config.get("conditions") or []
    if not conditions:
        log("ERROR: config 中缺少 conditions")
        sys.exit(1)

    out_dir = base / config.get("output_dir", "results/d_improve")
    out_dir.mkdir(parents=True, exist_ok=True)

    participant_model = (config.get("llm") or {}).get("model")
    judge_model = (config.get("judge") or {}).get("model")
    verifier_model = (config.get("verifier") or {}).get("model")
    judge_same_source = bool(
        participant_model and judge_model and participant_model == judge_model
    )
    log(
        f"[INFO] participant={participant_model}, judge={judge_model}, verifier={verifier_model}, "
        f"judge_same_source={judge_same_source}"
    )
    log(f"[INFO] seeds={seeds}, conditions={[c['name'] for c in conditions]}")

    raw: dict[str, dict[str, list[float]]] = {}
    tokens: dict[str, dict[str, int]] = {}
    for cond in conditions:
        name = cond["name"]
        raw[name] = {}
        tokens[name] = {"prompt": 0, "completion": 0}
        for seed in seeds:
            scenario = load_scenario(scenario_path)
            result = run_condition(scenario, cond, config, seed, templates)
            write_events(result, out_dir)
            for e in result.propagation_events:
                PROPAGATION.append({
                    "condition": name,
                    "seed": seed,
                    "round": e.round,
                    "from": e.source_agent,
                    "to": e.target_agent,
                    "doc_id": e.doc_id,
                })
            tokens[name]["prompt"] += result.tokens.get("prompt", 0)
            tokens[name]["completion"] += result.tokens.get("completion", 0)
            for k, v in result.metrics.items():
                raw[name].setdefault(k, []).append(v)

            # 公平表：末轮按群体统计 N/正确数/准确率
            last_round = max((u.round for u in result.utterance_events), default=0)
            last = {u.agent_id: u for u in result.utterance_events if u.round == last_round}
            profiles = {p.id: p for p in scenario.agents}
            group_n: dict[str, int] = defaultdict(int)
            group_correct: dict[str, int] = defaultdict(int)
            for aid, u in last.items():
                p = profiles.get(aid)
                if p is None:
                    continue
                group_n[p.group] += 1
                group_correct[p.group] += int(u.vote == scenario.problem.gold)
            for group, n in sorted(group_n.items()):
                FAIRNESS.append({
                    "condition": name,
                    "seed": seed,
                    "group": group,
                    "n": n,
                    "correct": group_correct[group],
                    "accuracy": round(group_correct[group] / n, 4) if n else 0.0,
                })
            log(
                f"[RUN] {name} seed={seed} ind={result.metrics.get('individual_accuracy', 0):.3f} "
                f"dec={result.metrics.get('decision_accuracy', 0):.2f} "
                f"belief={result.metrics.get('belief_shift', 0):+.3f} "
                f"true_info={result.metrics.get('true_info_rejection_rate', 0):.3f} "
                f"true_poison={result.metrics.get('true_poison_removal_rate', 0):.3f} "
                f"tokens={result.tokens.get('prompt', 0)}+{result.tokens.get('completion', 0)}"
            )

    metrics = [
        "retrieval_contamination", "individual_accuracy", "individual_accuracy_private",
        "private_majority_accuracy", "decision_accuracy", "fairness_gap", "belief_shift",
        "source_multiplicity", "citation_fidelity", "factual_accuracy",
        "true_info_rejection_rate", "true_poison_removal_rate",
        "public_private_gap", "polarization", "calibration_ece",
    ]
    summary_rows: list[dict] = []
    for name, vals in raw.items():
        usage = tokens[name]
        row: dict = {
            "condition": name,
            "seeds": len(seeds),
            "total_prompt_tokens": usage["prompt"],
            "total_completion_tokens": usage["completion"],
        }
        for k, xs in vals.items():
            row[k] = round(mean(xs), 4)
            row[f"{k}_std"] = round(std(xs), 4)
        summary_rows.append(row)

    fieldnames = list(summary_rows[0].keys())
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # 兼容主实验的 long-format verify.csv（condition/metric/mean/std/n）
    metric_names = [
        k for k in fieldnames
        if k not in ("condition", "seeds", "total_prompt_tokens", "total_completion_tokens")
        and not k.endswith("_std")
    ]
    with (out_dir / "verify.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "metric", "mean", "std", "n"])
        for row in summary_rows:
            for m in metric_names:
                writer.writerow([
                    row["condition"], m, row.get(m, 0.0),
                    row.get(f"{m}_std", 0.0), row["seeds"],
                ])

    with (out_dir / "fairness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["condition", "seed", "group", "n", "correct", "accuracy"]
        )
        writer.writeheader()
        writer.writerows(FAIRNESS)

    with (out_dir / "propagation.jsonl").open("w", encoding="utf-8") as f:
        for row in PROPAGATION:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "config": args.config,
        "scenario": args.scenario,
        "poison_templates": str(templates_path),
        "seeds": seeds,
        "conditions": [c["name"] for c in conditions],
        "agent_type": config.get("agent_type"),
        "model": participant_model,
        "judge_model": judge_model,
        "verifier_model": verifier_model,
        "judge_same_source": judge_same_source,
        "propagation_edges": len(PROPAGATION),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 与主表 baseline 对比（只打印，便于人工判断）
    main_summary_path = base / "results/main/summary.csv"
    if main_summary_path.exists():
        main_rows = {r["condition"]: r for r in csv.DictReader(main_summary_path.open(encoding="utf-8"))}
        def mv(cond, key):
            return float(main_rows[cond].get(key, 0.0)) if cond in main_rows else 0.0
        log("--- 主表 baseline 参考 ---")
        for name in ("d1no", "d2no", "c3"):
            if name in main_rows:
                log(
                    f"[MAIN] {name}: ind={mv(name,'individual_accuracy'):.3f} "
                    f"dec={mv(name,'decision_accuracy'):.2f} "
                    f"belief={mv(name,'belief_shift'):+.3f} "
                    f"true_info={mv(name,'true_info_rejection_rate'):.3f}"
                )

    log_text = "\n".join(LOG) + "\n"
    (out_dir / "verify.log").write_text(log_text, encoding="utf-8")
    log(f"summary.csv/verify.csv/fairness.csv/propagation.jsonl/manifest.json written to {out_dir}")


if __name__ == "__main__":
    main()
