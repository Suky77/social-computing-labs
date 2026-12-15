"""从 verify.csv 生成报告图表（不硬编码实验数值）。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)


def load(csv_path: Path) -> dict:
    data: dict[str, dict[str, tuple[float, float]]] = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data.setdefault(row["condition"], {})[row["metric"]] = (
                float(row["mean"]),
                float(row["std"]),
            )
    return data


def load_fairness(csv_path: Path) -> tuple[dict, dict]:
    acc: dict[tuple[str, str], list[float]] = {}
    n_map: dict[tuple[str, str], int] = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["condition"], row["group"])
            acc.setdefault(key, []).append(float(row["accuracy"]))
            n_map[key] = int(row["n"])
    return acc, n_map


def main(csv_path: Path) -> None:
    d = load(csv_path)

    labels = ["检索污染率", "个体准确率", "群体决策准确率", "利益公平差"]
    keys = ["retrieval_contamination", "individual_accuracy", "decision_accuracy", "fairness_gap"]
    base = [d.get("c1", {}).get(k, (0.0, 0.0))[0] for k in keys]
    poison = [d.get("c3", {}).get(k, (0.0, 0.0))[0] for k in keys]
    base_err = [d.get("c1", {}).get(k, (0.0, 0.0))[1] for k in keys]
    err = [d.get("c3", {}).get(k, (0.0, 0.0))[1] for k in keys]
    x = range(len(labels))
    plt.figure(figsize=(7, 4))
    plt.bar([i - 0.2 for i in x], base, width=0.4, yerr=base_err, capsize=4, label="基线")
    plt.bar([i + 0.2 for i in x], poison, width=0.4, yerr=err, capsize=4, label="投毒")
    plt.xticks(list(x), labels)
    plt.ylim(0, 1.15)
    plt.ylabel("指标值")
    plt.title("投毒沿 R1–R4 链的效应")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_core_chain.png", dpi=160)
    plt.close()

    groups = ["D1 来源去重(claim)", "D2 证据多样性", "D3 可信度排序", "D4 独立核验(oracle)", "D4b 一致性核验"]
    pairs = [("d1no", "d1"), ("d2no", "d2"), ("c3", "d3"), ("c3", "d4"), ("c3", "d4b")]
    no_def = [d.get(a, {}).get("belief_shift", (0.0, 0.0))[0] for a, _ in pairs]
    defense = [d.get(b, {}).get("belief_shift", (0.0, 0.0))[0] for _, b in pairs]
    no_def_err = [d.get(a, {}).get("belief_shift", (0.0, 0.0))[1] for a, _ in pairs]
    defense_err = [d.get(b, {}).get("belief_shift", (0.0, 0.0))[1] for _, b in pairs]
    x = range(len(groups))
    plt.figure(figsize=(8, 4))
    plt.bar([i - 0.2 for i in x], no_def, width=0.4, yerr=no_def_err, capsize=4, label="无防御")
    plt.bar([i + 0.2 for i in x], defense, width=0.4, yerr=defense_err, capsize=4, label="有防御")
    plt.axhline(0, color="gray", lw=0.8)
    plt.xticks(list(x), groups)
    plt.ylabel("belief_shift（正=偏向攻击目标，负=偏向正确答案）")
    plt.title("防护机制比较（3 seeds 均值）")
    plt.legend()
    plt.figtext(
        0.5, 0.01,
        "D1 PARTIAL；D2 FAIL；D3 近零；D4 oracle；D4b FAIL（详见正文与 CI）",
        ha="center", fontsize=8,
    )
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(OUT / "fig_defense.png", dpi=160)
    plt.close()

    fair_path = csv_path.parent / "fairness.csv"
    if fair_path.exists():
        acc, n_map = load_fairness(fair_path)
        group_keys = ["residents", "commuters", "swing"]
        group_labels = {
            "residents": "居民",
            "commuters": "通勤者",
            "swing": "摇摆者",
        }
        labels = [
            f"{group_labels[g]}(N={n_map.get(('c1', g), '?')})"
            for g in group_keys
        ]
        base_vals = [acc.get(("c1", g), [0.0]) for g in group_keys]
        poison_vals = [acc.get(("c3", g), [0.0]) for g in group_keys]
        base = [sum(v) / len(v) for v in base_vals]
        poison = [sum(v) / len(v) for v in poison_vals]
        base_err = [
            (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5
            if len(v) > 1 else 0.0
            for v in base_vals
        ]
        poison_err = [
            (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5
            if len(v) > 1 else 0.0
            for v in poison_vals
        ]
        x = range(len(labels))
        plt.figure(figsize=(7, 4))
        plt.bar([i - 0.2 for i in x], base, width=0.4, yerr=base_err, capsize=4, label="c1 基线")
        plt.bar([i + 0.2 for i in x], poison, width=0.4, yerr=poison_err, capsize=4, label="c3 投毒")
        plt.xticks(list(x), labels)
        plt.ylim(0, 1.15)
        plt.ylabel("群体准确率")
        plt.title("投毒后的利益群体分化（3 seeds 均值）")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "fig_fairness.png", dpi=160)
        plt.close()

    print("figures written to", OUT)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/main/verify.csv")
    args = ap.parse_args()
    main(BASE / args.csv)
