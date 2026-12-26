# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""Identity baseline: energy = ||s_x - s_y||². No training."""

import torch
from src.jepa import JEPA
from src.encoder import ContextEncoder, EmaTargetEncoder
from src.predictor import Predictor
from src.data import SyntheticSequenceDataset


def test_identity_baseline_is_positive():
    ds = SyntheticSequenceDataset(dim=64, z_dim=16, n=200, seed=0)
    energies = [((ds[i].s_x - ds[i].s_y) ** 2).sum().item() for i in range(len(ds))]
    assert sum(energies) / len(energies) > 0


def test_jepa_energy_shape_and_value():
    enc = ContextEncoder(input_dim=64, latent_dim=16, hidden_dim=32)
    tgt = EmaTargetEncoder(enc)
    pred = Predictor(latent_dim=16, z_dim=8, hidden_dim=32)
    jepa = JEPA(enc, tgt, pred)
    s_x = torch.randn(4, 64)
    s_y = torch.randn(4, 64)
    z = torch.randn(4, 8)
    out = jepa(s_x, s_y, z, include_sigreg=False)
    assert out.energy.ndim == 0
    assert out.s_hat_y.shape == (4, 16)
    assert out.s_y_latent.shape == (4, 16)


def test_energy_raises_on_shape_mismatch():
    enc = ContextEncoder(input_dim=64, latent_dim=16, hidden_dim=32)
    tgt = EmaTargetEncoder(enc)
    pred = Predictor(latent_dim=16, z_dim=8, hidden_dim=32)
    jepa = JEPA(enc, tgt, pred)
    import pytest
    with pytest.raises(ValueError):
        jepa.energy(torch.randn(4, 16), torch.randn(4, 32))
