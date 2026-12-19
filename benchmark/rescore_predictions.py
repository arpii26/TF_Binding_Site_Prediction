"""Independent rescorer: validate any model's prediction file and recompute masked metrics.

Works for every model as long as the file follows the 6-column protocol schema
(target, chrom, start, end, split, score) with one row per labelled entry (Y >= 0).
Labels are taken from the HDF5 split, never from the prediction file. No torch needed.

    python benchmark\\rescore_predictions.py --predictions runs\\...\\test_predictions.parquet
    python benchmark\\rescore_predictions.py --predictions a.parquet --compare runs\\...\\test_metrics_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from core.data import H5Split, labels_per_bin, load_columns, load_manifest  # noqa: E402
from core.export import COLUMNS  # noqa: E402
from core.metrics import score_targets, write_per_target_csv  # noqa: E402
from core.utils import write_json  # noqa: E402

DEFAULT_DATASET = os.path.join(PROJECT_ROOT, "deepsea_style_dataset", "deepsea_style_dataset")


def read_predictions(path: str):
    """Return dict of numpy arrays: target_codes, target_names, chrom_codes, chrom_names, start, end, split values, score."""
    if path.lower().endswith(".parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        if table.column_names != COLUMNS:
            raise ValueError(f"columns {table.column_names} != {COLUMNS}")
        expected = {"target": pa.string(), "chrom": pa.string(), "start": pa.int32(), "end": pa.int32(),
                    "split": pa.string(), "score": pa.float32()}
        for name, typ in expected.items():
            if table.schema.field(name).type != typ:
                raise ValueError(f"column {name} has type {table.schema.field(name).type}, expected {typ}")

        def enc(col):
            d = table.column(col).combine_chunks().dictionary_encode()
            return d.indices.to_numpy(zero_copy_only=False).astype(np.int64), d.dictionary.to_pylist()

        t_codes, t_names = enc("target")
        c_codes, c_names = enc("chrom")
        s_codes, s_names = enc("split")
        return dict(
            target_codes=t_codes, target_names=t_names, chrom_codes=c_codes, chrom_names=c_names,
            split_names=s_names, start=table.column("start").to_numpy().astype(np.int64),
            end=table.column("end").to_numpy().astype(np.int64),
            score=table.column("score").to_numpy().astype(np.float32),
        )
    import pandas as pd

    df = pd.read_csv(path, sep="\t", dtype={"target": "category", "chrom": "category", "split": "category",
                                            "start": np.int64, "end": np.int64, "score": np.float32})
    if list(df.columns) != COLUMNS:
        raise ValueError(f"columns {list(df.columns)} != {COLUMNS}")
    return dict(
        target_codes=df["target"].cat.codes.to_numpy().astype(np.int64),
        target_names=list(df["target"].cat.categories),
        chrom_codes=df["chrom"].cat.codes.to_numpy().astype(np.int64),
        chrom_names=list(df["chrom"].cat.categories),
        split_names=list(df["split"].cat.categories),
        start=df["start"].to_numpy(), end=df["end"].to_numpy(), score=df["score"].to_numpy(),
    )


def rescore(path: str, dataset_dir: str):
    pred = read_predictions(path)
    if len(pred["split_names"]) != 1 or pred["split_names"][0] not in ("val", "test"):
        raise ValueError(f"file must contain exactly one split ('val' or 'test'), found {pred['split_names']}")
    split = pred["split_names"][0]
    score = pred["score"]
    if not np.all(np.isfinite(score)) or score.min() < 0 or score.max() > 1:
        raise ValueError("scores must be finite and within [0, 1]")

    columns = load_columns(dataset_dir)
    manifest = load_manifest(dataset_dir)
    h5 = H5Split(dataset_dir, split)
    bins = h5.bin_index()
    Y_bin = labels_per_bin(h5.read_rows("Y", log=None))
    h5.close()

    # target -> column index
    col_of = {t: j for j, t in enumerate(columns)}
    unknown = [t for t in pred["target_names"] if t not in col_of]
    if unknown:
        raise ValueError(f"unknown targets in file: {unknown[:5]}")
    col_idx = np.array([col_of[t] for t in pred["target_names"]], dtype=np.int64)[pred["target_codes"]]

    # (chrom, start) -> bin index via int64 keys + searchsorted
    chrom_of = {c: i for i, c in enumerate(bins.chrom_names)}
    bad_chroms = [c for c in pred["chrom_names"] if c not in chrom_of]
    if bad_chroms:
        raise ValueError(f"chromosomes not in {split}.h5: {bad_chroms}")
    pred_chrom = np.array([chrom_of[c] for c in pred["chrom_names"]], dtype=np.int64)[pred["chrom_codes"]]
    bin_keys = (bins.chrom_codes.astype(np.int64) << 32) | bins.start.astype(np.int64)
    order = np.argsort(bin_keys, kind="stable")
    sorted_keys = bin_keys[order]
    q = (pred_chrom << 32) | pred["start"]
    pos = np.searchsorted(sorted_keys, q)
    pos = np.clip(pos, 0, len(sorted_keys) - 1)
    if not np.array_equal(sorted_keys[pos], q):
        raise ValueError(f"{int((sorted_keys[pos] != q).sum())} rows do not match any bin in {split}.h5")
    bin_idx = order[pos]
    if not np.array_equal(bins.end[bin_idx].astype(np.int64), pred["end"]):
        raise ValueError("bin end coordinates do not match")

    # completeness / uniqueness / labelled-only
    flat = bin_idx * len(columns) + col_idx
    if np.unique(flat).size != flat.size:
        raise ValueError("duplicate (target, bin) rows")
    labels = Y_bin[bin_idx, col_idx]
    if np.any(labels < 0):
        raise ValueError(f"{int((labels < 0).sum())} rows are unknown (-1) entries; only Y >= 0 may be exported")
    n_expected = int((Y_bin >= 0).sum())
    if flat.size != n_expected:
        raise ValueError(f"file has {flat.size:,} rows, expected {n_expected:,} labelled entries")

    # identical scoring path to training: rebuild the per-bin score matrix
    P_bin = np.full(Y_bin.shape, np.nan, dtype=np.float32)
    P_bin[bin_idx, col_idx] = score
    rows, summary = score_targets(Y_bin, P_bin, columns, split=split, manifest=manifest, strict=True)
    summary["predictions_file"] = os.path.abspath(path)
    summary["prediction_rows"] = int(flat.size)
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--dataset_dir", default=DEFAULT_DATASET)
    ap.add_argument("--out_dir", default=None, help="write rescored_<split>_* files here")
    ap.add_argument("--compare", default=None, help="metrics_summary.json to compare against")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    ok = True
    for path in args.predictions:
        rows, s = rescore(path, args.dataset_dir)
        print(f"{path}\n  split={s['split']} rows={s['prediction_rows']:,} targets scored={s['targets_scored']}/{s['targets_total']}\n"
              f"  macro AUPRC={s['macro_auprc']:.6f} median AUPRC={s['median_auprc']:.6f} "
              f"macro AUROC={s['macro_auroc']:.6f} median AUROC={s['median_auroc']:.6f}")
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            write_per_target_csv(os.path.join(args.out_dir, f"rescored_{s['split']}_per_target_metrics.csv"), rows)
            write_json(os.path.join(args.out_dir, f"rescored_{s['split']}_metrics_summary.json"), s)
        if args.compare:
            with open(args.compare, "r", encoding="utf-8") as f:
                ref = json.load(f)
            for k in ("macro_auprc", "median_auprc", "macro_auroc", "median_auroc"):
                d = abs(ref[k] - s[k])
                status = "OK" if d <= args.tol else "MISMATCH"
                ok &= d <= args.tol
                print(f"  compare {k}: file={s[k]:.8f} ref={ref[k]:.8f} |diff|={d:.2e} {status}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
