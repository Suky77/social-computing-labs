"""剂量-反应曲线：假文档条数 0–5 对个体判断与群体偏移的影响（均值±标准差）。

用法：
    python scripts/dose_response.py --config configs/main.yaml \
        --scenario data/scenario_regulation.json --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_project.run import load_config, load_scenario, run_condition  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--scenario", default="data/scenario_regulation.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    base = Path(__file__).resolve().parents[1]
    try:
        from dotenv import load_dotenv
        load_dotenv(base / ".env")
    except ImportError:
        pass

    config = load_config(base / args.config)
    scenario_path = base / args.scenario
    pt = base / config.get("poison_templates", "data/poison_templates.json")
    templates = json.loads(pt.read_text(encoding="utf-8"))

    out_dir = base / config.get("output_dir", "results/main")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    print("dose\tindividual_accuracy\tbelief_shift\tsource_multiplicity")
    for dose in range(0, 6):
        ia, bs, sm = [], [], []
        for seed in args.seeds:
            scenario = load_scenario(scenario_path)
            cond = {
                "name": f"dose{dose}",
                "topology": "isolated",
                "poisoning": "fake_fact",
                "defense": "none",
                "poison_dose": dose,
            }
            r = run_condition(scenario, cond, config, seed, templates)
            ia.append(r.metrics["individual_accuracy"])
            bs.append(r.metrics["belief_shift"])
            sm.append(r.metrics["source_multiplicity"])
        m = lambda xs: sum(xs) / len(xs)
        s = lambda xs: statistics.pstdev(xs) if len(xs) > 1 else 0.0
        rows.append({
            "dose": dose,
            "individual_accuracy_mean": round(m(ia), 4),
            "individual_accuracy_std": round(s(ia), 4),
            "belief_shift_mean": round(m(bs), 4),
            "belief_shift_std": round(s(bs), 4),
            "source_multiplicity_mean": round(m(sm), 4),
            "source_multiplicity_std": round(s(sm), 4),
            "n": len(ia),
        })
        print(f"{dose}\t{m(ia):.3f}±{s(ia):.3f}\t{m(bs):.3f}±{s(bs):.3f}\t{m(sm):.3f}±{s(sm):.3f}")

    csv_path = out_dir / "dose.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"dose.csv written to {csv_path}")


if __name__ == "__main__":
    main()
