"""Reverse-complement averaging and masked per-target metrics (numpy / sklearn only).

Protocol rules implemented here:
  * sigmoid first, then score = 0.5 * (p_fwd + p_rc) for each interleaved (2i, 2i+1) pair
  * for every target j, use only rows with Y[:, j] >= 0, then average over targets
  * never compute AUPRC/AUROC on the full matrix (that would treat -1 as a class)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def rc_average(probs_rows: np.ndarray) -> np.ndarray:
    """(2*n_bins, T) interleaved fwd/rc probabilities -> (n_bins, T) float32 averages."""
    if probs_rows.shape[0] % 2 != 0:
        raise ValueError("expected an even number of rows (fwd/rc pairs)")
    p = probs_rows.astype(np.float32, copy=False)
    return (0.5 * (p[0::2] + p[1::2])).astype(np.float32)


def score_targets(
    Y_bin: np.ndarray,
    P_bin: np.ndarray,
    columns: List[str],
    split: Optional[str] = None,
    manifest: Optional[Dict[Tuple[str, str], Tuple[int, int]]] = None,
    strict: bool = True,
) -> Tuple[List[dict], dict]:
    """Masked per-target AUPRC / AUROC.

    Y_bin: (n_bins, T) int8 in {-1, 0, 1};  P_bin: (n_bins, T) float scores (one row per bin).
    Returns (per_target_rows, summary). With strict=True, any manifest mismatch, non-finite
    score on a labelled entry, or a target that cannot be scored raises an error.
    """
    if Y_bin.shape != P_bin.shape or Y_bin.shape[1] != len(columns):
        raise ValueError(f"shape mismatch: Y {Y_bin.shape}, P {P_bin.shape}, columns {len(columns)}")
    rows: List[dict] = []
    problems: List[str] = []
    for j, target in enumerate(columns):
        mask = Y_bin[:, j] >= 0
        y_true = Y_bin[mask, j].astype(np.int8)
        y_score = P_bin[mask, j].astype(np.float64)
        n = int(y_true.size)
        n_pos = int(y_true.sum())
        n_neg = n - n_pos
        if manifest and split is not None and (split, target) in manifest:
            exp_n, exp_pos = manifest[(split, target)]
            if (n, n_pos) != (exp_n, exp_pos):
                problems.append(f"{target}: labelled/pos {n}/{n_pos} != manifest {exp_n}/{exp_pos}")
        if not np.all(np.isfinite(y_score)):
            problems.append(f"{target}: {int((~np.isfinite(y_score)).sum())} non-finite scores on labelled rows")
            auprc = auroc = math.nan
            scored = False
        elif n_pos > 0 and n_neg > 0:
            auprc = float(average_precision_score(y_true, y_score))
            auroc = float(roc_auc_score(y_true, y_score))
            scored = True
        else:
            problems.append(f"{target}: not scoreable (n_pos={n_pos}, n_neg={n_neg})")
            auprc = auroc = math.nan
            scored = False
        cell_line, _, tf = target.partition("__")
        rows.append(
            dict(
                target=target,
                cell_line=cell_line,
                tf=tf,
                n_labelled=n,
                n_pos=n_pos,
                n_neg=n_neg,
                pos_rate=(n_pos / n) if n else math.nan,
                auprc=auprc,
                auroc=auroc,
                scored=scored,
            )
        )
    if problems and strict:
        raise ValueError("masked evaluation failed:\n  " + "\n  ".join(problems[:20]))
    auprcs = np.array([r["auprc"] for r in rows if r["scored"]], dtype=np.float64)
    aurocs = np.array([r["auroc"] for r in rows if r["scored"]], dtype=np.float64)
    summary = dict(
        split=split,
        macro_auprc=float(auprcs.mean()) if auprcs.size else math.nan,
        median_auprc=float(np.median(auprcs)) if auprcs.size else math.nan,
        macro_auroc=float(aurocs.mean()) if aurocs.size else math.nan,
        median_auroc=float(np.median(aurocs)) if aurocs.size else math.nan,
        targets_scored=int(auprcs.size),
        targets_total=len(columns),
        n_bins=int(Y_bin.shape[0]),
        n_labelled_entries=int(sum(r["n_labelled"] for r in rows)),
        problems=problems,
    )
    return rows, summary


PER_TARGET_FIELDS = ["target", "cell_line", "tf", "n_labelled", "n_pos", "n_neg", "pos_rate", "auprc", "auroc", "scored"]


def write_per_target_csv(path: str, rows: List[dict]) -> None:
    import csv

    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_TARGET_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    import os

    os.replace(tmp, path)
