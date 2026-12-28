# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
data.py — (s_x, s_y, z) pair dataset + synthetic generator.

In production, DANGBridge writes pairs to a persistent store (SQLite or
a JSONL file) tagged with their input_dim. The JEPA core only ever sees
pairs from the *same* dimension — the bridge refuses mixed-dim pairs
before they reach this module.

For the standalone JEPA build (Stage J0), SyntheticSequenceDataset
generates pairs from a known linear transformation, which lets us verify
the energy-vs-identity-baseline check before any BRAIN integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional
import math
import torch
from torch.utils.data import Dataset


@dataclass
class Pair:
    s_x: torch.Tensor       # [D]
    s_y: torch.Tensor       # [D]
    z: torch.Tensor         # [z_dim] or empty
    dim: int                # D, for dimension-partitioned batching
    turn_id: Optional[str] = None
    outcome: Optional[float] = None


class SyntheticSequenceDataset(Dataset):
    """s_{t+1} = A @ s_t + noise. Trivial to predict once g_phi learns A.

    `dim` is explicit (no default) — the JEPA core is not dimension-agnostic,
    and this dataset must match the encoder's pinned input_dim.
    """
    def __init__(
        self,
        dim: int,
        z_dim: int = 64,
        n: int = 10000,
        noise: float = 0.01,
        seed: int = 0,
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        
        self.dim = int(dim)
        self.z_dim = int(z_dim)
        g = torch.Generator().manual_seed(seed)
        
        # ── Generate normalized data ──
        # A is scaled so that A @ s_x has similar magnitude to s_x
        self.A = torch.randn(dim, dim, generator=g) * (0.1 / math.sqrt(dim))
        self.states = torch.randn(n + 1, dim, generator=g)
        self.noise = float(noise)
        
        # Pre-compute all pairs and normalize
        self._pairs = []
        for i in range(len(self.states) - 1):
            s_x = self.states[i]
            s_y = self.A @ s_x + self.noise * torch.randn_like(s_x)
            z = torch.randn(self.z_dim, generator=g) if self.z_dim > 0 else torch.zeros(0)
            
            # ── Normalize to unit variance ──
            # This prevents the encoder from receiving huge inputs
            s_x = s_x / (s_x.std() + 1e-8)
            s_y = s_y / (s_y.std() + 1e-8)
            
            self._pairs.append(Pair(s_x=s_x, s_y=s_y, z=z, dim=self.dim))
    
    def __len__(self) -> int:
        return len(self._pairs)
    
    def __getitem__(self, i: int) -> Pair:
        return self._pairs[i]

class PairBuffer:
    """Accumulated (s_x, s_y, z) pairs, dimension-partitioned.

    The bridge appends pairs; the calibration loop calls `batch(dim, n)`
    to pull a same-dimension batch. Pairs with mixed dims are never
    returned together — same discipline as semantic_similarity.cosine()'s
    shape guard.
    """

    def __init__(self, max_per_dim: int = 10000):
        self._by_dim: dict[int, list[Pair]] = {}
        self._max = int(max_per_dim)

    def append(self, pair: Pair) -> None:
        bucket = self._by_dim.setdefault(pair.dim, [])
        bucket.append(pair)
        if len(bucket) > self._max:
            del bucket[: len(bucket) - self._max]

    def dims(self) -> list[int]:
        return sorted(self._by_dim.keys())

    def count(self, dim: int) -> int:
        return len(self._by_dim.get(dim, []))

    def batch(self, dim: int, n: int, generator: Optional[torch.Generator] = None):
        bucket = self._by_dim.get(dim, [])
        if not bucket:
            return None
        idx = torch.randperm(len(bucket), generator=generator)[: min(n, len(bucket))]
        items = [bucket[i] for i in idx.tolist()]
        s_x = torch.stack([p.s_x for p in items])
        s_y = torch.stack([p.s_y for p in items])
        z = torch.stack([p.z for p in items]) if self._by_dim and items[0].z.numel() > 0 else None
        return s_x, s_y, z
