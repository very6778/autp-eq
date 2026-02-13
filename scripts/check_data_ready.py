#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-manifest", default="data/clean_manifest.csv")
    ap.add_argument("--paired-manifest", default="data/paired_manifest.csv")
    ap.add_argument("--labels-dir", default="data/labels")
    return ap.parse_args()


def count_rows(path: Path) -> tuple[int, Counter]:
    if not path.exists():
        return 0, Counter()
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    split_counter = Counter(r.get("split", "unknown") for r in rows)
    return len(rows), split_counter


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f if _.strip())


def main() -> int:
    args = parse_args()
    clean_path = Path(args.clean_manifest)
    paired_path = Path(args.paired_manifest)
    labels_dir = Path(args.labels_dir)

    clean_n, clean_split = count_rows(clean_path)
    paired_n, paired_split = count_rows(paired_path)
    train_n = count_jsonl(labels_dir / "train.jsonl")
    val_n = count_jsonl(labels_dir / "val.jsonl")
    test_n = count_jsonl(labels_dir / "test.jsonl")

    print(f"[clean_manifest] {clean_path} rows={clean_n} split={dict(clean_split)}")
    print(f"[paired_manifest] {paired_path} rows={paired_n} split={dict(paired_split)}")
    print(f"[labels] train={train_n} val={val_n} test={test_n}")

    ok = clean_n > 0 and paired_n > 0 and train_n > 0 and val_n > 0 and test_n > 0
    if ok:
        print("\n[ready] Data pipeline is ready. You can start training.")
        print("python src/train.py --train-jsonl data/labels/train.jsonl --val-jsonl data/labels/val.jsonl")
        return 0

    print("\n[not-ready] Missing at least one required artifact.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
