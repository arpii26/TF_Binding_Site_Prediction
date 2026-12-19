"""Training mini-batch sources that avoid HDF5 random-access chunk amplification.

  gpu    : whole train X/Y resident on the GPU as int8 (~10.6 GB); global shuffle via randperm
  ram    : whole train X/Y in host RAM as int8; global shuffle via numpy permutation
  stream : low-RAM fallback; reads K random chunk-aligned slabs, shuffles within the buffer

Every source is re-seeded per epoch (seed + epoch) so resumed runs see the same order.
"""
from __future__ import annotations

import math
from typing import Iterator, Optional, Tuple

import numpy as np
import torch

from .data import H5Split


class GpuResidentBatches:
    def __init__(self, split: H5Split, device: torch.device, batch_size: int, seed: int,
                 n_rows: Optional[int] = None, log=print):
        self.n = split.n_rows if n_rows is None else int(n_rows)
        self.bs = int(batch_size)
        self.seed = int(seed)
        self.device = device
        self.X = torch.empty((self.n, 4, split.X.shape[2]), dtype=torch.int8, device=device)
        self.Y = torch.empty((self.n, split.Y.shape[1]), dtype=torch.int8, device=device)
        step = split.slab_rows()
        for a in range(0, self.n, step):
            b = min(self.n, a + step)
            self.X[a:b].copy_(torch.from_numpy(split.X[a:b]))
            self.Y[a:b].copy_(torch.from_numpy(split.Y[a:b]))
        log(f"[data] train resident on {device}: rows={self.n:,}")

    def __len__(self) -> int:
        return math.ceil(self.n / self.bs)

    def epoch(self, epoch: int) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed * 1000 + epoch)
        perm = torch.randperm(self.n, device=self.device, generator=g)
        for i in range(0, self.n, self.bs):
            idx = perm[i:i + self.bs]
            yield self.X[idx].float(), self.Y[idx]


class HostRamBatches:
    def __init__(self, split: H5Split, device: torch.device, batch_size: int, seed: int,
                 n_rows: Optional[int] = None, log=print):
        self.n = split.n_rows if n_rows is None else int(n_rows)
        self.bs = int(batch_size)
        self.seed = int(seed)
        self.device = device
        self.X = split.read_rows("X", self.n, log=log)
        self.Y = split.read_rows("Y", self.n, log=log)

    def __len__(self) -> int:
        return math.ceil(self.n / self.bs)

    def epoch(self, epoch: int):
        rng = np.random.default_rng(self.seed * 1000 + epoch)
        perm = rng.permutation(self.n)
        nb = self.device.type == "cuda"
        for i in range(0, self.n, self.bs):
            idx = perm[i:i + self.bs]
            xb_cpu = torch.from_numpy(self.X[idx])
            yb_cpu = torch.from_numpy(self.Y[idx])
            if nb:
                xb_cpu = xb_cpu.pin_memory()
                yb_cpu = yb_cpu.pin_memory()
            xb = xb_cpu.to(self.device, non_blocking=nb).float()
            yb = yb_cpu.to(self.device, non_blocking=nb)
            yield xb, yb


class ChunkStreamBatches:
    def __init__(self, split: H5Split, device: torch.device, batch_size: int, seed: int,
                 n_rows: Optional[int] = None, chunks_in_buffer: int = 16, log=print):
        self.split = split
        self.n = split.n_rows if n_rows is None else int(n_rows)
        self.bs = int(batch_size)
        self.seed = int(seed)
        self.device = device
        self.k = max(1, int(chunks_in_buffer))
        c = split.chunk_rows
        self.slabs = [(a, min(self.n, a + c)) for a in range(0, self.n, c)]
        log(f"[data] train streaming: {len(self.slabs)} slabs of {c} rows, {self.k} slabs per buffer")

    def __len__(self) -> int:
        return math.ceil(self.n / self.bs)

    def _emit(self, X: np.ndarray, Y: np.ndarray):
        nb = self.device.type == "cuda"
        return (torch.from_numpy(X).to(self.device, non_blocking=nb).float(),
                torch.from_numpy(Y).to(self.device, non_blocking=nb))

    def epoch(self, epoch: int):
        rng = np.random.default_rng(self.seed * 1000 + epoch)
        order = rng.permutation(len(self.slabs))
        carry_x = carry_y = None
        for g in range(0, len(order), self.k):
            xs, ys = [], []
            if carry_x is not None:
                xs.append(carry_x)
                ys.append(carry_y)
            for s in order[g:g + self.k]:
                a, b = self.slabs[s]
                xs.append(self.split.X[a:b])
                ys.append(self.split.Y[a:b])
            X = np.concatenate(xs)
            Y = np.concatenate(ys)
            perm = rng.permutation(X.shape[0])
            n_full = (X.shape[0] // self.bs) * self.bs
            for i in range(0, n_full, self.bs):
                idx = perm[i:i + self.bs]
                yield self._emit(X[idx], Y[idx])
            rest = perm[n_full:]
            carry_x, carry_y = (X[rest], Y[rest]) if rest.size else (None, None)
        if carry_x is not None:
            yield self._emit(carry_x, carry_y)
