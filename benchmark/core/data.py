"""HDF5 access, key parsing and manifest loading for the DeepSEA-style v2 dataset.

Layout (verified on all three splits):
    X    int8  (N, 4, 1000)   one-hot, channel order A, C, G, T
    Y    int8  (N, 495)       1 = bound, 0 = not bound, -1 = unknown
    keys object (N,)          rows 2i / 2i+1 = "chrom:start-end" / "chrom:start-end:rc"

This module is torch-free so metrics/export/rescoring can run without a GPU stack.
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

N_TARGETS = 495
SEQ_LEN = 1000
SPLIT_FILES = {"train": "train.h5", "val": "val.h5", "test": "test.h5"}


# --------------------------------------------------------------------------- metadata
def load_columns(dataset_dir: str) -> List[str]:
    """Return the 495 target ids in the exact order of _columns.tsv."""
    path = os.path.join(dataset_dir, "_columns.tsv")
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines or lines[0] != "pair_id":
        raise ValueError(f"{path}: expected header 'pair_id', got {lines[:1]}")
    cols = lines[1:]
    if len(cols) != N_TARGETS:
        raise ValueError(f"{path}: expected {N_TARGETS} targets, found {len(cols)}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"{path}: duplicate target ids")
    return cols


def load_manifest(dataset_dir: str) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """(split, target) -> (n_labelled, n_pos) from _check_per_target.tsv (optional file)."""
    path = os.path.join(dataset_dir, "_check_per_target.tsv")
    if not os.path.exists(path):
        return {}
    out: Dict[Tuple[str, str], Tuple[int, int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out[(row["split"], row["target"])] = (int(row["n_labelled"]), int(row["n_pos"]))
    return out


# --------------------------------------------------------------------------- keys
@dataclass
class BinIndex:
    """Genomic coordinates of the unique (forward) bins of one split, in file order."""

    chrom_names: List[str]
    chrom_codes: np.ndarray  # int16, (n_bins,)
    start: np.ndarray  # int32, (n_bins,)
    end: np.ndarray  # int32, (n_bins,)

    @property
    def n_bins(self) -> int:
        return int(self.start.shape[0])

    def chrom_array(self) -> np.ndarray:
        return np.asarray(self.chrom_names, dtype=object)[self.chrom_codes]


def parse_keys(raw_keys) -> BinIndex:
    """Validate forward/:rc interleaving and parse forward keys into coordinates."""
    keys = [k.decode("utf-8") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in raw_keys]
    if len(keys) % 2 != 0:
        raise ValueError(f"odd number of rows ({len(keys)}); expected interleaved fwd/rc pairs")
    n_bins = len(keys) // 2
    chrom_to_code: Dict[str, int] = {}
    codes = np.empty(n_bins, dtype=np.int16)
    start = np.empty(n_bins, dtype=np.int32)
    end = np.empty(n_bins, dtype=np.int32)
    for i in range(n_bins):
        fwd, rc = keys[2 * i], keys[2 * i + 1]
        if fwd.endswith(":rc") or rc != fwd + ":rc":
            raise ValueError(f"broken fwd/rc pairing at rows {2 * i}/{2 * i + 1}: {fwd!r}, {rc!r}")
        chrom, span = fwd.split(":")
        s, e = span.split("-")
        code = chrom_to_code.setdefault(chrom, len(chrom_to_code))
        codes[i] = code
        start[i] = int(s)
        end[i] = int(e)
    names = [None] * len(chrom_to_code)
    for name, code in chrom_to_code.items():
        names[code] = name
    return BinIndex(chrom_names=names, chrom_codes=codes, start=start, end=end)


# --------------------------------------------------------------------------- HDF5 split
class H5Split:
    """Thin wrapper around one split file with chunk-aware sequential reading.

    The X dataset is chunked as (~6k-18k rows, 1, 16-32 positions): random single-row
    access touches hundreds of chunks (~29 ms/row measured), so everything here reads
    contiguous slabs whose size is a multiple of the chunk row count.
    """

    def __init__(self, dataset_dir: str, split: str):
        if split not in SPLIT_FILES:
            raise ValueError(f"unknown split {split!r}")
        self.split = split
        self.path = os.path.join(dataset_dir, SPLIT_FILES[split])
        self._f = h5py.File(self.path, "r")
        self.X = self._f["X"]
        self.Y = self._f["Y"]
        n = self.X.shape[0]
        if self.X.shape[1:] != (4, SEQ_LEN):
            raise ValueError(f"{self.path}: X shape {self.X.shape}, expected (N, 4, {SEQ_LEN})")
        if self.Y.shape != (n, N_TARGETS):
            raise ValueError(f"{self.path}: Y shape {self.Y.shape}, expected ({n}, {N_TARGETS})")
        if n % 2 != 0:
            raise ValueError(f"{self.path}: odd row count {n}")
        self.n_rows = n
        self.n_bins = n // 2
        self.chunk_rows = int(self.X.chunks[0]) if self.X.chunks else 4096

    # slab size: multiple of the chunk row count, always even (keeps fwd/rc pairs together)
    def slab_rows(self, target_rows: int = 65536) -> int:
        k = max(1, target_rows // self.chunk_rows)
        s = k * self.chunk_rows
        return s if s % 2 == 0 else 2 * s

    def read_rows(self, which: str, n_rows: Optional[int] = None, log=print) -> np.ndarray:
        ds = self._f[which]
        n = self.n_rows if n_rows is None else int(n_rows)
        out = np.empty((n,) + ds.shape[1:], dtype=ds.dtype)
        step = self.slab_rows()
        t0 = time.time()
        for a in range(0, n, step):
            b = min(n, a + step)
            ds.read_direct(out, np.s_[a:b], np.s_[a:b])
        if log:
            log(f"[data] read {self.split}.{which} rows={n:,} ({out.nbytes / 2**30:.2f} GiB) in {time.time() - t0:.1f}s")
        return out

    def bin_index(self) -> BinIndex:
        return parse_keys(self._f["keys"][:])

    def nbytes(self, which: str, n_rows: Optional[int] = None) -> int:
        ds = self._f[which]
        n = self.n_rows if n_rows is None else int(n_rows)
        return int(n * int(np.prod(ds.shape[1:])) * ds.dtype.itemsize)

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def labels_per_bin(Y_rows: np.ndarray) -> np.ndarray:
    """Collapse interleaved rows to one label row per bin, checking fwd == rc labels."""
    y_fwd, y_rc = Y_rows[0::2], Y_rows[1::2]
    if not np.array_equal(y_fwd, y_rc):
        raise ValueError("forward and reverse-complement label rows differ")
    return np.ascontiguousarray(y_fwd)
