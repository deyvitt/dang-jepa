# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
predictor.py — JEPA predictor g_phi.

g_phi: [s_x_latent; z] -> s_hat_y_latent

Operates entirely in the fixed latent space (latent_dim). z is a
conditioning vector derived from BRAIN's turn state (touched_synapse_keys,
intent node, probe type — encoded by DANGBridge). The predictor never sees
the raw observation dimension; it only sees latent embeddings.

z is concatenated, not prepended as tokens: our s_x is a pooled vector,
not a sequence, so there is no sequence for attention to attend over.
A 2-layer MLP with a residual connection is sufficient and fast.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Predictor(nn.Module):
    """g_phi: [s_x_latent; z] -> s_hat_y_latent.

    latent_dim and z_dim are fixed at construction. The predictor has no
    awareness of the observation dimension — that is the encoder's job.
    """

    def __init__(self, latent_dim: int = 384, z_dim: int = 192, hidden_dim: int = 2048):
        # former z_dim: int = 64, we thought 128 initially, but we try 192
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if z_dim < 0:
            raise ValueError(f"z_dim must be non-negative, got {z_dim}")

        self.latent_dim = int(latent_dim)
        self.z_dim = int(z_dim)
        self.hidden_dim = int(hidden_dim)

        self.z_proj = nn.Linear(self.z_dim, self.z_dim) if self.z_dim > 0 else None
        self.net = nn.Sequential(
            nn.Linear(self.latent_dim + self.z_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def forward(self, s_x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if self.z_dim > 0:
            if z is None:
                z = torch.zeros(
                    (s_x.shape[0], self.z_dim),
                    device=s_x.device,
                    dtype=s_x.dtype,
                )
            z = self.z_proj(z) if self.z_proj is not None else z
            inp = torch.cat([s_x, z], dim=-1)
        else:
            inp = s_x
        return self.net(inp) + s_x  # residual: predict a delta from s_x
