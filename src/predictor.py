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
from typing import Optional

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
        
        # ── Split into proj / layers / out_proj to match forward() ──
        self.proj = nn.Linear(self.latent_dim + self.z_dim, self.hidden_dim)
        self.layers = nn.ModuleList([
            nn.GELU(),
        ])
        self.out_proj = nn.Linear(self.hidden_dim, self.latent_dim)
    
    def forward(
        self,
        s_x_latent: torch.Tensor,
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict next latent: [B, latent_dim] + [B, z_dim] -> [B, latent_dim]."""
        if z is not None and z.numel() > 0:
            h = torch.cat([s_x_latent, z], dim=-1)
        else:
            h = s_x_latent
        
        h = self.proj(h)
        for layer in self.layers:
            h = layer(h)
        out = self.out_proj(h)
        
        # Residual connection
        out = out + s_x_latent
        
        # ── Forward-pass sanitization: prevent NaN/Inf from propagating ──
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        out = torch.clamp(out, -10.0, 10.0)
        
        return out
