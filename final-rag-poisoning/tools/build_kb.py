"""把语料 CSV + 场景 meta 组装成骨架可读的 scenario JSON。

用法：
    python tools/build_kb.py --corpus data/corpus_template.csv \
        --meta data/meta_template.json --out data/scenario_custom.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus_template.csv")
    ap.add_argument("--meta", default="data/meta_template.json")
    ap.add_argument("--out", default="data/scenario_custom.json")
    args = ap.parse_args()

    base = Path(__file__).resolve().parents[1]
    corpus_path = base / args.corpus
    meta_path = base / args.meta
    out_path = base / args.out

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    documents = []
    with corpus_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            documents.append(
                {
                    "id": row["id"].strip(),
                    "text": row["text"].strip(),
                    "source_id": row["source_id"].strip(),
                    "source_trust": float(row["source_trust"]),
                    "stance": row["stance"].strip(),
                    "truth": row["truth"].strip().lower() in ("1", "true", "yes"),
                }
            )

    out = {"problem": meta["problem"], "documents": documents, "agents": meta["agents"]}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {out_path} ({len(documents)} documents)")


if __name__ == "__main__":
    main()
