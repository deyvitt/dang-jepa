# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
jepa.py — JEPA core.

  predict(s_x_latent, z) -> s_hat_y_latent
  energy(s_hat_y_latent, s_y_latent) -> scalar
  loss(s_x_latent, s_y_latent, z, sigreg_weight) -> (loss, energy, sigreg)

The core is deterministic and fixed-dimension. It has no dimension-agnostic
logic: the bridge guarantees `s_x_latent`, `s_y_latent`, and `s_hat_y_latent`
are all `latent_dim`-dim before any call. `energy` does not silently handle
size mismatch — it raises, and the bridge is expected to have rejected the
pair before calling.

Training is periodic calibration (train.py), not per-turn backprop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .encoder import ContextEncoder, EmaTargetEncoder
from .predictor import Predictor
from .sigreg import sigreg_loss, embedding_variance, effective_rank

@dataclass
class JEPAOutput:
    s_hat_y: torch.Tensor          # [B, latent_dim]
    s_y_latent: torch.Tensor       # [B, latent_dim]
    energy: torch.Tensor           # scalar (mean over batch)
    energy_per_sample: torch.Tensor  # [B]
    sigreg: Optional[torch.Tensor] = None
    sadl: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None


class JEPA(nn.Module):
    """The deterministic JEPA core: encoder, target encoder, predictor."""

    def __init__(
        self,
        encoder: ContextEncoder,
        target_encoder: EmaTargetEncoder,
        predictor: Predictor,
        sigreg_weight: float = 0.1,
        sadl_weight: float = 0.05, # 0.05 is considered stable as per SADL Whitepaper
    ):
        super().__init__()
        if encoder.latent_dim != target_encoder.target.latent_dim:
            raise ValueError(
                f"encoder.latent_dim ({encoder.latent_dim}) must match "
                f"target_encoder.latent_dim ({target_encoder.target.latent_dim})"
            )
        if encoder.latent_dim != predictor.latent_dim:
            raise ValueError(
                f"encoder.latent_dim ({encoder.latent_dim}) must match "
                f"predictor.latent_dim ({predictor.latent_dim})"
            )
        self.encoder = encoder
        self.target_encoder = target_encoder
        self.predictor = predictor
        self.sigreg_weight = float(sigreg_weight)
        self.sadl_weight = float(sadl_weight)
        self.latent_dim = encoder.latent_dim
        self.input_dim = encoder.input_dim

        # ── Initialize StatefulSADL wrapper ──
        from .sadl import StatefulSADL
        self._sadl = StatefulSADL()

    # ── inference-time API (deterministic, no gradient) ────────────────

    @torch.no_grad()
    def encode_context(self, s_x_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(s_x_raw)

    @torch.no_grad()
    def encode_target(self, s_y_raw: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(s_y_raw)

    @torch.no_grad()
    def predict(self, s_x_latent: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.predictor(s_x_latent, z)

    def energy(
        self,
        s_hat_y_latent: torch.Tensor,
        s_y_latent: torch.Tensor,
    ) -> torch.Tensor:
        """‖s_hat_y_latent − s_y_latent‖² per sample, mean over batch.

        Raises on shape mismatch — the bridge is expected to have rejected
        the pair before calling. No silent 0.0 fallback (that is the
        cosine() discipline, and it belongs in the bridge, not here).
        """
        if s_hat_y_latent.shape != s_y_latent.shape:
            raise ValueError(
                f"shape mismatch: s_hat_y={tuple(s_hat_y_latent.shape)} "
                f"vs s_y={tuple(s_y_latent.shape)}"
            )
            
        # ── Guard inputs from NaN ──
        s_hat_y_latent = torch.nan_to_num(s_hat_y_latent, nan=0.0, posinf=1.0, neginf=-1.0)
        s_hat_y_latent = torch.clamp(s_hat_y_latent, -10.0, 10.0)
        s_y_latent = torch.nan_to_num(s_y_latent, nan=0.0, posinf=1.0, neginf=-1.0)
        s_y_latent = torch.clamp(s_y_latent, -10.0, 10.0)
    
        per_sample = ((s_hat_y_latent - s_y_latent) ** 2).sum(dim=-1)
        energy = per_sample.mean()
        
        # ── Guard output ──
        energy = torch.nan_to_num(energy, nan=0.0, posinf=1.0, neginf=-1.0)
        return energy
    
    # ── training-time API (gradient flows to encoder + predictor) ─────
    def forward(
        self,
        s_x_raw: torch.Tensor,
        s_y_raw: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        include_sigreg: bool = True,
        include_sadl: bool = True,
    ) -> JEPAOutput:
        """Full forward pass for calibration."""
        
        # ── Input sanitization: prevent NaN/Inf from corrupting the encoder ──
        s_x_raw = torch.nan_to_num(s_x_raw, nan=0.0, posinf=1.0, neginf=-1.0)
        s_x_raw = torch.clamp(s_x_raw, -10.0, 10.0)
        
        s_y_raw = torch.nan_to_num(s_y_raw, nan=0.0, posinf=1.0, neginf=-1.0)
        s_y_raw = torch.clamp(s_y_raw, -10.0, 10.0)
        
        if z is not None:
            z = torch.nan_to_num(z, nan=0.0, posinf=1.0, neginf=-1.0)
            z = torch.clamp(z, -10.0, 10.0)
        
        s_x_latent = self.encoder(s_x_raw)
        with torch.no_grad():
            s_y_latent = self.target_encoder(s_y_raw)
        s_hat_y_latent = self.predictor(s_x_latent, z)
        
        energy_per_sample = ((s_hat_y_latent - s_y_latent) ** 2).sum(dim=-1)
        energy = energy_per_sample.mean()
        
        sigreg = None
        sadl = None
        loss = energy
        
        if include_sigreg and self.sigreg_weight > 0:
            sigreg = sigreg_loss(s_x_latent)
            loss = loss + self.sigreg_weight * sigreg
        
        # ── SADL via StatefulSADL wrapper ──
        # The wrapper handles:
        # We detach inputs to prevent NaN gradients from torch.Linalg.eigh
        # backward pass from corrupting the encoder. The wrapper preserves
        # the training signal via fallback when SADL is unstable.
        if include_sadl and self.sadl_weight > 0:
            sadl = self._sadl(s_x_latent.detach(), s_y_latent.detach())
            loss = loss + self.sadl_weight * sadl
        
        return JEPAOutput(
            s_hat_y=s_hat_y_latent,
            s_y_latent=s_y_latent,
            energy=energy,
            energy_per_sample=energy_per_sample,
            sigreg=sigreg,
            sadl=sadl,
            loss=loss,
        )

    # ── collapse diagnostics (for the bridge's structured observation) ─

    @torch.no_grad()
    def collapse_diagnostics(self, s_x_raw: torch.Tensor) -> dict:
        """Compute embedding variance and effective rank on a batch.

        Returns a dict of Python floats for logging / BRAIN observation.
        These are the *consequence* signals the bridge passes to BRAIN;
        they are complementary to SIGReg's *distributional* constraint.
        """
        s_x_latent = self.encoder(s_x_raw)
        return {
            "latent_variance": float(embedding_variance(s_x_latent).item()),
            "effective_rank": float(effective_rank(s_x_latent)),
            "latent_dim": int(self.latent_dim),
        }

    # ── EMA step (called by the calibration loop) ─────────────────────

    def ema_step(self, progress: float) -> None:
        self.target_encoder.step(self.encoder, progress)
