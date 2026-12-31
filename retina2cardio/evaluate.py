"""Evaluate a frozen threshold on one held-out probability per participant."""

import argparse
import csv
import json

import numpy as np
from scipy.stats import rankdata


def metrics(labels, probabilities, threshold):
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if (
        p.ndim != 1
        or p.shape != y.shape
        or set(y) != {0, 1}
        or not np.all((0 <= p) & (p <= 1))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Require both binary classes, finite probabilities and a fixed threshold")
    positive = y == 1
    pred = p >= threshold
    tp, fn = int((pred & positive).sum()), int((~pred & positive).sum())
    tn, fp = int((~pred & ~positive).sum()), int((pred & ~positive).sum())
    n = tp + fn
    auc = (rankdata(p)[positive].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return dict(
        n=len(y),
        threshold=threshold,
        tp=tp,
        fn=fn,
        tn=tn,
        fp=fp,
        auc=float(auc),
        accuracy=(tp + tn) / len(y),
        sensitivity=tp / n,
        specificity=tn / (tn + fp),
        ppv=tp / (tp + fp) if tp + fp else None,
        npv=tn / (tn + fn) if tn + fn else None,
        macro_f1=tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", help="participant_id,label,screening_probability")
    p.add_argument("--threshold", type=float, required=True)
    args = p.parse_args()
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["participant_id"].strip() for r in rows]
    if not all(ids) or len(set(ids)) != len(rows):
        p.error("Expected one unique nonempty participant_id per row")
    print(
        json.dumps(
            metrics(
                [int(r["label"]) for r in rows],
                [float(r["screening_probability"]) for r in rows],
                args.threshold,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
