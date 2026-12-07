"""Score submission/submission.csv against data-demo/test_labels.csv.

This is a LOCAL convenience check only. `test_labels.csv` ships with the smoke
test dataset; the real competition test labels are hidden. Metrics reported:
ROC AUC (the expected leaderboard metric for binary pathologic classification),
plus accuracy @ 0.5 and log loss for context.

Pure standard library — runs with any Python 3, no venv needed.

Usage:
    python scripts/score_smoke_test.py \
        [--submission submission/submission.csv] \
        [--labels data-demo/test_labels.csv]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parents[1]


def read_uid_value(path: Path, value_col: str = "is_pathologic") -> dict[str, float]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "uid" not in reader.fieldnames:
            raise ValueError(f"{path}: missing 'uid' column")
        if value_col not in reader.fieldnames:
            raise ValueError(f"{path}: missing '{value_col}' column")
        return {row["uid"]: float(row[value_col]) for row in reader}


def roc_auc(y_true: list[int], y_score: list[float]) -> float:
    """Rank-based ROC AUC (handles ties), no numpy/sklearn dependency."""
    pairs = sorted(zip(y_score, y_true), key=lambda p: p[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0  # 1-indexed average rank for the tie group
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    n_pos = sum(t for _, t in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both classes present in labels to compute AUC")
    sum_ranks_pos = sum(r for r, (_, t) in zip(ranks, pairs) if t == 1)
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default=str(RUNTIME_DIR / "submission" / "submission.csv"))
    parser.add_argument("--labels", default=str(RUNTIME_DIR / "data-demo" / "test_labels.csv"))
    args = parser.parse_args()

    sub_path, lab_path = Path(args.submission), Path(args.labels)
    if not sub_path.exists():
        print(f"ERROR: submission not found: {sub_path}", file=sys.stderr)
        return 1
    if not lab_path.exists():
        print(f"SKIP: no local labels at {lab_path} (nothing to score against).")
        return 0

    preds = read_uid_value(sub_path)
    labels = read_uid_value(lab_path)

    missing = sorted(set(labels) - set(preds))
    if missing:
        print(
            f"ERROR: submission is missing {len(missing)}/{len(labels)} labelled uids "
            f"(e.g. {missing[:3]})",
            file=sys.stderr,
        )
        return 1

    uids = sorted(labels)
    y_true = [int(round(labels[u])) for u in uids]
    y_score = [preds[u] for u in uids]

    if min(y_score) < 0.0 or max(y_score) > 1.0:
        print("ERROR: predictions outside [0, 1]", file=sys.stderr)
        return 1

    auc = roc_auc(y_true, y_score)
    acc = sum(int((s >= 0.5) == bool(t)) for s, t in zip(y_score, y_true)) / len(y_true)
    eps = 1e-15
    logloss = -sum(
        t * math.log(min(max(s, eps), 1 - eps)) + (1 - t) * math.log(min(max(1 - s, eps), 1 - eps))
        for s, t in zip(y_score, y_true)
    ) / len(y_true)

    print(f"n            : {len(y_true)}  (pos={sum(y_true)}, neg={len(y_true) - sum(y_true)})")
    print(f"ROC AUC      : {auc:.4f}")
    print(f"accuracy@0.5 : {acc:.4f}")
    print(f"log loss     : {logloss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
