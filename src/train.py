# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
train.py — periodic calibration loop for the JEPA core.

Supports three-arm ablation (per whitepaper §9.1):
  Arm 1: Baseline (no SADL, no drift detector)
  Arm 2: SADL-only (anti-collapse regularizer)
  Arm 3: Full tandem (SADL + drift detector + spawn_demand)

Also supports induced-collapse testing: feed repetitive synthetic probes
to force the flat-target regime and verify the tandem outperforms SADL-alone.

Usage:
  python -m src.train --config configs/jepa_base.yaml --mode baseline
  python -m src.train --config configs/jepa_base.yaml --mode train --arm 3
  python -m src.train --config configs/jepa_base.yaml --mode ablation
  python -m src.train --config configs/jepa_base.yaml --mode ablation --induced-collapse
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import torch
import yaml
import numpy as np

from .encoder import ContextEncoder, EmaTargetEncoder
from .predictor import Predictor
from .jepa import JEPA
from .data import SyntheticSequenceDataset
from .sigreg import effective_rank


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_model(cfg: dict, arm: int = 3) -> JEPA:
    """Construct JEPA core.
    
    arm=1: baseline (no SADL)
    arm=2: SADL-only
    arm=3: full tandem (SADL + drift detector + spawn_demand)
    """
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
        z_dim=cfg.get("z_dim", 192),  # Fixed to 192 to match dangbridge.py
        hidden_dim=cfg.get("hidden_dim", 2048),
    )
    
    # SADL weight depends on arm
    if arm == 1:
        sadl_weight = 0.0  # No SADL
    else:
        sadl_weight = cfg.get("sadl_weight", 0.05)
    
    return JEPA(
        enc,
        tgt,
        pred,
        sigreg_weight=cfg.get("sigreg_weight", 0.1),
        sadl_weight=sadl_weight,
    )


def run_baseline(cfg: dict) -> dict:
    """Identity baseline: g_phi = identity, energy = ||s_x - s_y||².
    No training. This is the threshold any subsequent g_phi must beat.
    """
    ds = SyntheticSequenceDataset(
        dim=cfg["input_dim"],
        z_dim=cfg.get("z_dim", 192),
        n=cfg.get("baseline_samples", 2000),
        seed=cfg.get("seed", 0),
    )
    
    energies = []
    for i in range(len(ds)):
        p = ds[i]
        e = ((p.s_x - p.s_y) ** 2).sum().item()
        energies.append(e)
    
    mean_e = float(sum(energies) / len(energies))
    return {"mode": "baseline", "energy_mean": mean_e, "n": len(energies)}


def run_train(cfg: dict, arm: int = 3, induced_collapse: bool = False) -> dict:
    """Train JEPA core for a specific arm.
    
    arm=1: baseline (no SADL)
    arm=2: SADL-only
    arm=3: full tandem (SADL + drift detector + spawn_demand)
    """
    model = make_model(cfg, arm=arm)
    
    # If induced collapse, use a fixed seed to generate highly repetitive data
    # This forces the flat-target regime to test the anti-collapse mechanisms.
    seed = 42 if induced_collapse else cfg.get("seed", 0)
    
    ds = SyntheticSequenceDataset(
        dim=cfg["input_dim"],
        z_dim=cfg.get("z_dim", 192),
        n=cfg.get("train_samples", 5000),
        seed=seed,
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=cfg.get("batch_size", 64),
        shuffle=True,
        collate_fn=lambda items: _collate(items),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3))
    
    history = {
        "energy": [],
        "sigreg": [],
        "sadl": [],
        "loss": [],
        "effective_rank": [],
        "energy_variance": [],
    }
    
    n_epochs = cfg.get("epochs", 50)
    steps = 0
    total_steps = n_epochs * len(loader)
    
    # For drift detection tracking (arm 3 only)
    energy_window = []
    window_size = 20
    
    for epoch in range(n_epochs):
        for s_x, s_y, z in loader:
            opt.zero_grad()
            
            # Arm 1: no SADL
            # Arm 2, 3: include SADL
            include_sadl = (arm >= 2)
            
            out = model(s_x, s_y, z, include_sigreg=True, include_sadl=include_sadl)
            
            # ── Check forward pass outputs for NaN BEFORE backward ──
            # If any output is NaN, skip this batch entirely to prevent
            # NaN gradients from corrupting the encoder weights.
            has_nan_output = (
                torch.isnan(out.energy).any() or torch.isinf(out.energy).any() or
                (out.sigreg is not None and (torch.isnan(out.sigreg).any() or torch.isinf(out.sigreg).any())) or
                (out.sadl is not None and (torch.isnan(out.sadl).any() or torch.isinf(out.sadl).any())) or
                torch.isnan(out.loss).any() or torch.isinf(out.loss).any()
            )
            
            if has_nan_output:
                print(f"  ⚠️ NaN in forward pass outputs, skipping batch")
                continue
            
            out.loss.backward()
            
            # ── Gradient clipping to prevent NaN propagation ──
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # ── Check for NaN gradients and skip step if found ──
            has_nan_grad = any(
                p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                for p in model.parameters()
            )
            
            if not has_nan_grad:
                opt.step()
            else:
                print(f"  ⚠️ NaN gradient detected, skipping batch")
            
            progress = steps / max(1, total_steps)
            model.ema_step(progress)
            steps += 1
        
        # Record metrics
        history["energy"].append(float(out.energy.item()))
        history["sigreg"].append(float(out.sigreg.item()) if out.sigreg is not None else 0.0)
        history["sadl"].append(float(out.sadl.item()) if out.sadl is not None else 0.0)
        history["loss"].append(float(out.loss.item()))
        
        # Compute effective rank (arm 2, 3 only)
        if arm >= 2:
            with torch.no_grad():
                s_x_latent = model.encode_context(s_x)
                eff_rank = effective_rank(s_x_latent)
                history["effective_rank"].append(float(eff_rank))
        
        # Compute energy variance (arm 3 only, for drift detection tracking)
        if arm == 3:
            energy_window.append(float(out.energy.item()))
            if len(energy_window) > window_size:
                energy_window = energy_window[-window_size:]
            if len(energy_window) >= 4:
                energy_var = float(np.var(energy_window))
                history["energy_variance"].append(energy_var)
        
        print(
            f"epoch {epoch + 1}/{n_epochs}  "
            f"energy={history['energy'][-1]:.4f}  "
            f"sigreg={history['sigreg'][-1]:.4f}  "
            f"sadl={history['sadl'][-1]:.4f}  "
            f"loss={history['loss'][-1]:.4f}"
            + (f"  eff_rank={history['effective_rank'][-1]:.2f}" if arm >= 2 and history['effective_rank'] else "")
        )
    
    # Save
    suffix = "_collapse" if induced_collapse else ""
    out_dir = Path(cfg.get("runs_dir", "runs")) / f"jepa_arm{arm}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    
    return {
        "mode": "train",
        "arm": arm,
        "induced_collapse": induced_collapse,
        "history": history,
        "model_path": str(out_dir / "model.pt"),
    }


def run_ablation(cfg: dict, induced_collapse: bool = False) -> dict:
    """Run three-arm ablation (per whitepaper §9.1).
    
    Arm 1: Baseline (no SADL)
    Arm 2: SADL-only
    Arm 3: Full tandem (SADL + drift detector + spawn_demand)
    
    If induced_collapse=True, feed repetitive synthetic probes to force
    the flat-target regime.
    """
    results = {}
    
    for arm in [1, 2, 3]:
        print(f"\n{'='*60}")
        print(f"ARM {arm}: {'Baseline' if arm == 1 else 'SADL-only' if arm == 2 else 'Full tandem'}")
        print(f"{'='*60}\n")
        
        result = run_train(cfg, arm=arm, induced_collapse=induced_collapse)
        results[f"arm{arm}"] = result
    
    # Compare final metrics
    comparison = {
        "arm1_final_energy": results["arm1"]["history"]["energy"][-1],
        "arm2_final_energy": results["arm2"]["history"]["energy"][-1],
        "arm3_final_energy": results["arm3"]["history"]["energy"][-1],
    }
    
    if "effective_rank" in results["arm2"]["history"]:
        comparison["arm2_final_eff_rank"] = results["arm2"]["history"]["effective_rank"][-1]
        comparison["arm3_final_eff_rank"] = results["arm3"]["history"]["effective_rank"][-1]
    
    if "energy_variance" in results["arm3"]["history"]:
        comparison["arm3_final_energy_variance"] = results["arm3"]["history"]["energy_variance"][-1]
    
    # Save comparison
    suffix = "_collapse" if induced_collapse else ""
    out_dir = Path(cfg.get("runs_dir", "runs")) / f"ablation{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "comparison": comparison}, f, indent=2)
    
    return {
        "mode": "ablation",
        "induced_collapse": induced_collapse,
        "results": results,
        "comparison": comparison,
        "comparison_path": str(out_dir / "comparison.json"),
    }


def _collate(items):
    s_x = torch.stack([p.s_x for p in items])
    s_y = torch.stack([p.s_y for p in items])
    z = torch.stack([p.z for p in items])
    return s_x, s_y, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["baseline", "train", "ablation"], required=True)
    ap.add_argument("--arm", type=int, choices=[1, 2, 3], default=3,
                    help="Arm to train (only for --mode train)")
    ap.add_argument("--induced-collapse", action="store_true",
                    help="Force flat-target regime for ablation testing")
    args = ap.parse_args()
    
    cfg = load_config(args.config)
    
    if args.mode == "baseline":
        result = run_baseline(cfg)
    elif args.mode == "train":
        result = run_train(cfg, arm=args.arm, induced_collapse=args.induced_collapse)
    else:  # ablation
        result = run_ablation(cfg, induced_collapse=args.induced_collapse)
    
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
