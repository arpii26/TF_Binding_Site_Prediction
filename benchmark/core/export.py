"""Prediction export: one row per labelled entry (Y >= 0) after RC averaging.

Schema (fixed order):  target:string, chrom:string, start:int32, end:int32, split:string, score:float32
Rows are written target by target in _columns.tsv order, bins in file order within a target.
"""
from __future__ import annotations

import os
from typing import List

import numpy as np

from .data import BinIndex

COLUMNS = ["target", "chrom", "start", "end", "split", "score"]


def _arrow_schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("target", pa.string()),
            ("chrom", pa.string()),
            ("start", pa.int32()),
            ("end", pa.int32()),
            ("split", pa.string()),
            ("score", pa.float32()),
        ]
    )


def export_predictions(
    path: str,
    Y_bin: np.ndarray,
    P_bin: np.ndarray,
    columns: List[str],
    bins: BinIndex,
    split: str,
    fmt: str = "parquet",
) -> int:
    """Write predictions; returns the number of rows written."""
    if Y_bin.shape != P_bin.shape or Y_bin.shape[0] != bins.n_bins or Y_bin.shape[1] != len(columns):
        raise ValueError("shape mismatch between labels, scores, bins and columns")
    chrom_lut = np.asarray(bins.chrom_names, dtype=object)
    tmp = path + ".tmp"
    total = 0
    if fmt == "parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as e:  # pragma: no cover
            raise ImportError("pyarrow is required for parquet export (pip install pyarrow) or use fmt='tsv'") from e
        schema = _arrow_schema()
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            for j, target in enumerate(columns):
                idx = np.flatnonzero(Y_bin[:, j] >= 0)
                n = idx.size
                if n == 0:
                    continue
                score = P_bin[idx, j].astype(np.float32)
                if not np.all(np.isfinite(score)):
                    raise ValueError(f"non-finite scores for {target}")
                table = pa.Table.from_arrays(
                    [
                        pa.array([target] * n, type=pa.string()),
                        pa.array(chrom_lut[bins.chrom_codes[idx]], type=pa.string()),
                        pa.array(bins.start[idx], type=pa.int32()),
                        pa.array(bins.end[idx], type=pa.int32()),
                        pa.array([split] * n, type=pa.string()),
                        pa.array(score, type=pa.float32()),
                    ],
                    schema=schema,
                )
                writer.write_table(table)
                total += n
    elif fmt == "tsv":
        import pandas as pd

        with open(tmp, "w", newline="", encoding="utf-8") as f:
            f.write("\t".join(COLUMNS) + "\n")
            for j, target in enumerate(columns):
                idx = np.flatnonzero(Y_bin[:, j] >= 0)
                if idx.size == 0:
                    continue
                df = pd.DataFrame(
                    {
                        "target": target,
                        "chrom": chrom_lut[bins.chrom_codes[idx]],
                        "start": bins.start[idx].astype(np.int32),
                        "end": bins.end[idx].astype(np.int32),
                        "split": split,
                        "score": P_bin[idx, j].astype(np.float32),
                    },
                    columns=COLUMNS,
                )
                kw = dict(sep="\t", header=False, index=False, float_format="%.7g")
                try:  # pandas >= 1.5
                    df.to_csv(f, lineterminator="\n", **kw)
                except TypeError:  # pandas < 1.5
                    df.to_csv(f, line_terminator="\n", **kw)
                total += idx.size
    else:
        raise ValueError(f"unknown export format {fmt!r} (use 'parquet' or 'tsv')")
    os.replace(tmp, path)
    return total
