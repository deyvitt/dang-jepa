# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""SIGReg collapses to 0 for Gaussian embeddings, > 0 for degenerate ones."""

import torch
from src.sigreg import sigreg_loss, embedding_variance, effective_rank


def test_sigreg_low_for_gaussian():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2048, 64, generator=g)
    loss = sigreg_loss(x, num_slices=32)
    assert torch.isfinite(loss)
    assert loss.item() < 0.05, f"expected near-zero for Gaussian, got {loss.item()}"


def test_sigreg_high_for_collapsed():
    x = torch.ones(2048, 64) * 3.0  # all identical
    loss = sigreg_loss(x, num_slices=32)
    assert loss.item() > 0.1, f"expected large for collapsed, got {loss.item()}"


def test_variance_detects_collapse():
    g = torch.Generator().manual_seed(0)
    live = torch.randn(512, 64, generator=g)
    dead = torch.zeros(512, 64)
    assert embedding_variance(live).item() > 0.5
    assert embedding_variance(dead).item() == 0.0


def test_effective_rank_detects_dim_collapse():
    g = torch.Generator().manual_seed(0)
    full = torch.randn(512, 64, generator=g)
    low = torch.randn(512, 8, generator=g) @ torch.randn(8, 64, generator=g)
    assert effective_rank(full) > effective_rank(low) * 2
