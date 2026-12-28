# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
encoder.py — JEPA encoder + EMA target encoder.

Fixed latent dimension. Input dimension is pinned at construction by
DANGBridge; the encoder does not adapt to dimension changes. This is the
deterministic half of the hybrid: BRAIN is dimension-agnostic, JEPA is not.

  ContextEncoder : f_theta   — D -> hidden -> latent_dim
  EmaTargetEncoder : f'_theta' — EMA copy, stop-gradient, tau ramps 0.996 -> 1.0

Per the JEPA paper (Eq. 4-5), the target encoder sees the full input and
writes the answer key; the context encoder sees only the visible view.
Both compress to the same latent_dim.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


class ContextEncoder(nn.Module):
    """f_theta: observation -> latent embedding.
    Input dimension `input_dim` is a required constructor argument.
    It is pinned by DANGBridge on the first valid (s_x, s_y) pair and
    never changes. If BRAIN's embedding dimension changes, a new
    ContextEncoder is constructed — the old one is not mutated.
    """
    def __init__(self, input_dim: int, latent_dim: int = 384, hidden_dim: int = 2048):
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        
        # ── Split into proj / layers / out_proj to match forward() ──
        self.proj = nn.Linear(self.input_dim, self.hidden_dim)
        self.layers = nn.ModuleList([
            nn.GELU(),
        ])
        self.out_proj = nn.Linear(self.hidden_dim, self.latent_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode context: [B, input_dim] -> [B, latent_dim]."""
        h = self.proj(x)
        for layer in self.layers:
            h = layer(h)
        out = self.out_proj(h)
        
        # ── Forward-pass sanitization: prevent NaN/Inf from propagating ──
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        out = torch.clamp(out, -10.0, 10.0)
        
        return out

class EmaTargetEncoder(nn.Module):
    """f'_theta': EMA copy of ContextEncoder. Stop-gradient.

    theta' <- tau * theta' + (1 - tau) * theta, tau ramps tau_start -> tau_end
    as training progresses. The target encoder is never updated by backprop;
    only the context encoder's theta is.

    Per the paper, the target encoder sees the full input and writes the
    answer key. In our terms: s_y_raw (from activated VNIs) -> s_y_latent.
    """

    def __init__(
        self,
        context_encoder: ContextEncoder,
        tau_start: float = 0.996,
        tau_end: float = 1.0,
    ):
        super().__init__()
        self.target = copy.deepcopy(context_encoder)
        for p in self.target.parameters():
            p.requires_grad = False
        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        self.tau = self.tau_start

    @torch.no_grad()
    def step(self, context_encoder: ContextEncoder, progress: float) -> None:
        """Update theta' from theta. `progress` in [0, 1] across the
        calibration schedule; tau ramps from tau_start to tau_end."""
        progress = max(0.0, min(1.0, float(progress)))
        self.tau = self.tau_start + (self.tau_end - self.tau_start) * progress
        for pt, pc in zip(self.target.parameters(), context_encoder.parameters()):
            pt.data = self.tau * pt.data + (1.0 - self.tau) * pc.data

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.target(x)

    def reset_from(self, context_encoder: ContextEncoder) -> None:
        """Re-sync the target encoder to a fresh context encoder.
        Called when the encoder is re-instantiated (dimension change or
        full re-calibration)."""
        self.target.load_state_dict(context_encoder.state_dict())
        for p in self.target.parameters():
            p.requires_grad = False
        self.tau = self.tau_start
