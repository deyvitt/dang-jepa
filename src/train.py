# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
train.py — periodic calibration loop for the JEPA core.

Mirrors ProjectionBridge.calibrate_both_directions: train on accumulated
(s_x, s_y, z) pairs for a fixed number of epochs, then freeze. This is
NOT a per-turn backprop. It is a "re-forge the skull" event triggered
when the accumulated pair count crosses a learned threshold.

Usage:
    python -m src.train --config configs/jepa_base.yaml --mode baseline
    python -m src.train --config configs/jepa_base.yaml --mode train
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import yaml

from .encoder import ContextEncoder, EmaTargetEncoder
from .predictor import Predictor
from .jepa import JEPA
from .data import SyntheticSequenceDataset


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_model(cfg: dict) -> JEPA:
    enc = ContextEncoder(
        input_dim=cfg["input_dim"],
        latent_dim=cfg.get("latent_dim", 384),
        hidden_dim=cfg.get("hidden_dim", 2048),
    )
    tgt = EmaTargetEncoder(
        enc,
        tau_start=cfg.get("tau_start", 0.996),
        tau_end=cfg.get("tau_end", 1.0),
    )
    pred = Predictor(
        latent_dim=cfg.get("latent_dim", 384),
        z_dim=cfg.get("z_dim", 64),
        hidden_dim=cfg.get("hidden_dim", 2048),
    )
    return JEPA(
        enc,
        tgt,
        pred,
        sigreg_weight=cfg.get("sigreg_weight", 0.1),
    )


def run_baseline(cfg: dict) -> dict:
    """Identity baseline: g_phi = identity, energy = ||s_x - s_y||².

    No training. This is the threshold any subsequent g_phi must beat.
    """
    ds = SyntheticSequenceDataset(
        dim=cfg["input_dim"],
        z_dim=cfg.get("z_dim", 64),
        n=cfg.get("baseline_samples", 2000),
        seed=cfg.get("seed", 0),
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.get("batch_size", 64))

    energies = []
    for batch in loader:
        # Access Pair fields via collate — DataLoader returns dict-like
        # if Pair is a dataclass with tensor fields; simplest: iterate.
        pass

    # DataLoader over dataclass objects needs a custom collate.
    # Simpler: iterate directly for the baseline.
    energies = []
    for i in range(len(ds)):
        p = ds[i]
        e = ((p.s_x - p.s_y) ** 2).sum().item()
        energies.append(e)

    mean_e = float(sum(energies) / len(energies))
    return {"mode": "baseline", "energy_mean": mean_e, "n": len(energies)}


def run_train(cfg: dict) -> dict:
    model = make_model(cfg)
    ds = SyntheticSequenceDataset(
        dim=cfg["input_dim"],
        z_dim=cfg.get("z_dim", 64),
        n=cfg.get("train_samples", 5000),
        seed=cfg.get("seed", 0),
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=cfg.get("batch_size", 64),
        shuffle=True,
        collate_fn=lambda items: _collate(items),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3))

    history = {"energy": [], "sigreg": [], "loss": []}
    n_epochs = cfg.get("epochs", 50)
    steps = 0
    total_steps = n_epochs * len(loader)

    for epoch in range(n_epochs):
        for s_x, s_y, z in loader:
            opt.zero_grad()
            out = model(s_x, s_y, z, include_sigreg=True)
            out.loss.backward()
            opt.step()
            progress = steps / max(1, total_steps)
            model.ema_step(progress)
            steps += 1
        history["energy"].append(float(out.energy.item()))
        history["sigreg"].append(float(out.sigreg.item()) if out.sigreg is not None else 0.0)
        history["loss"].append(float(out.loss.item()))
        print(
            f"epoch {epoch + 1}/{n_epochs}  "
            f"energy={history['energy'][-1]:.4f}  "
            f"sigreg={history['sigreg'][-1]:.4f}  "
            f"loss={history['loss'][-1]:.4f}"
        )

    # Save
    out_dir = Path(cfg.get("runs_dir", "runs")) / "jepa"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return {"mode": "train", "history": history, "model_path": str(out_dir / "model.pt")}


def _collate(items):
    s_x = torch.stack([p.s_x for p in items])
    s_y = torch.stack([p.s_y for p in items])
    z = torch.stack([p.z for p in items])
    return s_x, s_y, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["baseline", "train"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mode == "baseline":
        result = run_baseline(cfg)
    else:
        result = run_train(cfg)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
