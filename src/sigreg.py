# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
sigreg.py — SIGReg anti-collapse regularization.

Epps-Pulley statistic on random 1D projections of the embedding batch
against a standard Gaussian. One hyperparameter (lambda, the trade-off
between prediction loss and regularization). No stop-gradient, no EMA
teacher, no whitening layer — those are handled elsewhere (EMA is the
target encoder's job; the stop-gradient is in EmaTargetEncoder).

This is the *internal* anti-collapse constraint. BRAIN's AdaptiveParameter
on jepa_energy is the *external* outcome-validity constraint. Both are
needed: SIGReg prevents collapse by construction inside the loss; BRAIN
catches collapse by consequence at the signal level.

Reference: LeJEPA (Balestriero & LeCun) — isotropic Gaussian is the
optimal embedding distribution, and the Epps-Pulley test measures
departure from it with linear complexity.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


def _epps_pulley_statistic(projected: torch.Tensor, n_freq: int = 17) -> torch.Tensor:
    """Epps-Pulley test statistic for a batch of 1D projected samples.

    projected: [B] — B samples from the projected distribution.
    Returns a scalar; lower = closer to N(0,1).

    Uses the characteristic-function form of the Epps-Pulley test,
    integrated over a fixed frequency grid. Differentiable in `projected`.
    """
    # Frequency grid t_k = k / n_freq for k = 1..n_freq
    ks = torch.arange(1, n_freq + 1, device=projected.device, dtype=projected.dtype)
    t = ks / float(n_freq)  # [n_freq]

    # Empirical characteristic function at each t:
    # phi_hat(t) = mean_i exp(i * t * x_i)
    # We only need the real and imaginary parts.
    tx = projected.unsqueeze(-1) * t.unsqueeze(0)  # [B, n_freq]
    cos_tx = torch.cos(tx).mean(dim=0)  # [n_freq]
    sin_tx = torch.sin(tx).mean(dim=0)  # [n_freq]

    # Reference N(0,1) characteristic function: exp(-t^2 / 2)
    phi_ref = torch.exp(-0.5 * t * t)  # [n_freq]

    # |phi_hat - phi_ref|^2 = (cos_tx - phi_ref)^2 + sin_tx^2
    diff_sq = (cos_tx - phi_ref) ** 2 + sin_tx ** 2

    # Weighted by the reference density (Gaussian weight exp(-t^2)):
    # integral over t of |phi_hat - phi_ref|^2 * exp(-t^2) dt
    weight = torch.exp(-t * t)
    # Trapezoidal-like weighting on the grid; t is uniformly spaced so
    # the sum is proportional to the integral.
    return (diff_sq * weight).sum() / float(n_freq)


def sigreg_loss(
    embeddings: torch.Tensor,
    num_slices: int = 64,
    n_freq: int = 17,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """SIGReg: isotropic-Gaussian moment matching via random projections.

    embeddings: [B, D] — a batch of latent embeddings.
    Returns a scalar; add `lambda * sigreg_loss(batch)` to the JEPA loss.

    Projects the batch onto `num_slices` random 1D directions and averages
    the Epps-Pulley statistic across slices. The projections are random
    and re-drawn each call — no learned projection matrix, no extra params.
    """
    if embeddings.dim() != 2:
        raise ValueError(f"embeddings must be [B, D], got shape {tuple(embeddings.shape)}")
    B, D = embeddings.shape
    if B < 2:
        return torch.zeros((), device=embeddings.device, dtype=embeddings.dtype)

    # Normalize embeddings first — SIGReg is about the *distribution shape*
    # of the embedding, not its scale. Mean-centering and unit-variance
    # normalization per-dimension would change the test; instead, project
    # onto random directions and test each projection's marginal.
    #
    # Random projection matrix: [D, num_slices]
    if generator is not None:
        proj = torch.randn(D, num_slices, generator=generator, device=embeddings.device, dtype=embeddings.dtype)
    else:
        proj = torch.randn(D, num_slices, device=embeddings.device, dtype=embeddings.dtype)
    proj = proj / (proj.norm(dim=0, keepdim=True) + 1e-8)

    projected = embeddings @ proj  # [B, num_slices]

    # Average Epps-Pulley statistic across slices
    stats = [
        _epps_pulley_statistic(projected[:, i], n_freq=n_freq)
        for i in range(num_slices)
    ]
    return torch.stack(stats).mean()


def embedding_variance(embeddings: torch.Tensor) -> torch.Tensor:
    """Mean per-dimension variance across the batch. Zero = complete collapse.

    Used by the bridge's structured observation to detect collapse by
    consequence, complementary to sigreg_loss's distributional constraint.
    """
    if embeddings.shape[0] < 2:
        return torch.zeros((), device=embeddings.device, dtype=embeddings.dtype)
    return embeddings.var(dim=0).mean()


def effective_rank(embeddings: torch.Tensor, eps: float = 1e-9) -> float:
    """Effective rank of the embedding batch (Roy & Vetterli).

    A proxy for dimensional collapse: if the batch spans a low-rank
    subspace, eff_rank << D. Returned as a Python float for logging.
    """
    if embeddings.shape[0] < 2:
        return 0.0
    with torch.no_grad():
        # Center the batch
        x = embeddings - embeddings.mean(dim=0, keepdim=True)
        # Singular values
        try:
            s = torch.linalg.svdvals(x)
        except RuntimeError:
            return 0.0
        s = s[s > eps]
        if s.numel() == 0:
            return 0.0
        p = s / s.sum()
        entropy = -(p * torch.log(p + 1e-12)).sum()
        return float(torch.exp(entropy).item())
