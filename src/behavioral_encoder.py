# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
behavioral_encoder.py — Online-learned behavioral encoder.

Replaces the hash-based DefaultProbeEncoder with a neural network that
learns to map attacker probes to latent vectors based on BEHAVIORAL
features (cadence, concurrency, tool progression, session rhythm).

The encoder learns online from accumulated probe pairs via contrastive
learning: similar attack behaviors → nearby vectors, different behaviors
→ distant vectors.

Falls back to hash encoder until enough data accumulates (min 50 probes).
"""
from __future__ import annotations
import logging
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.parser import AttackerProbe

logger = logging.getLogger("behavioral_encoder")


# ═══════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION — behavioral features from raw probe
# ═══════════════════════════════════════════════════════════════════════

# Canonical feature keys we extract (order matters for the NN input)
FEATURE_KEYS = [
    "inter_probe_delay_ms",       # cadence
    "concurrency_level",          # parallelism
    "session_duration_sec",       # session length
    "payload_entropy",            # payload complexity
    "tool_class_numeric",         # tool type (encoded)
    "target_depth",               # URL depth
    "is_attacker_suspected",      # suspicion flag
    "repeat_count",               # repeated probes
    "distinct_targets",           # target diversity
    "error_rate",                 # 4xx/5xx ratio
]

# Tool class → numeric mapping (deterministic)
TOOL_CLASS_MAP = {
    "dir_enum": 0,
    "sqli_exploit": 1,
    "xss_probe": 2,
    "auth_bypass": 3,
    "privilege_escalation": 4,
    "data_exfil": 5,
    "recon": 6,
    "fingerprint": 7,
    "transaction": 8,
    "tool_call": 9,
    "unknown": 10,
}


def extract_behavioral_features(probe: AttackerProbe) -> np.ndarray:
    """Extract a fixed-length behavioral feature vector from a probe.
    
    This is the KEY to making the encoder learn meaningful patterns.
    Instead of hashing the raw features (which produces random vectors),
    we extract SEMANTIC behavioral features that capture attack patterns.
    """
    features = probe.features or {}
    vec = np.zeros(len(FEATURE_KEYS), dtype=np.float32)
    
    # 1. Inter-probe delay (cadence) — normalized to [0, 1]
    delay_ms = float(features.get("inter_probe_delay_ms", -1))
    vec[0] = np.clip(delay_ms / 10000.0, 0.0, 1.0) if delay_ms >= 0 else 0.5
    
    # 2. Concurrency level — normalized
    concurrency = float(features.get("concurrency_level", 1))
    vec[1] = np.clip(concurrency / 100.0, 0.0, 1.0)
    
    # 3. Session duration — normalized
    duration = float(features.get("session_duration_sec", 0))
    vec[2] = np.clip(duration / 3600.0, 0.0, 1.0)
    
    # 4. Payload entropy — computed from payload_signature
    payload = str(features.get("payload_signature", ""))
    if payload:
        # Shannon entropy approximation
        from collections import Counter
        counts = Counter(payload)
        total = len(payload)
        entropy = -sum((c/total) * np.log2(c/total + 1e-10) for c in counts.values())
        vec[3] = np.clip(entropy / 8.0, 0.0, 1.0)
    else:
        vec[3] = 0.0
    
    # 5. Tool class — numeric encoding
    tool_class = str(features.get("tool_class", "unknown"))
    vec[4] = float(TOOL_CLASS_MAP.get(tool_class, 10)) / 10.0
    
    # 6. Target depth — URL path depth
    target = str(probe.target_asset or "")
    depth = target.count("/")
    vec[5] = np.clip(depth / 10.0, 0.0, 1.0)
    
    # 7. Suspicion flag
    vec[6] = 1.0 if features.get("is_attacker_suspected", False) else 0.0
    
    # 8. Repeat count (how many times this target was hit)
    vec[7] = np.clip(float(features.get("repeat_count", 0)) / 10.0, 0.0, 1.0)
    
    # 9. Distinct targets in session
    vec[8] = np.clip(float(features.get("distinct_targets", 1)) / 50.0, 0.0, 1.0)
    
    # 10. Error rate (from prior probes)
    vec[9] = np.clip(float(features.get("error_rate", 0.0)), 0.0, 1.0)
    
    return vec


# ═══════════════════════════════════════════════════════════════════════
# THE NEURAL ENCODER
# ═══════════════════════════════════════════════════════════════════════

class BehavioralEncoderNet(nn.Module):
    """Small MLP that maps behavioral features to latent vectors.
    
    Architecture:
      Input:  10-dim behavioral feature vector
      Hidden: 64 → 128 → 64 (with LayerNorm + ReLU)
      Output: output_dim latent vector (L2-normalized)
    
    The network is trained via contrastive learning on probe pairs.
    """
    
    def __init__(self, input_dim: int = 10, hidden_dim: int = 128, output_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.output_dim = output_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map behavioral features to L2-normalized latent vector."""
        z = self.net(x)
        # L2 normalize — ensures vectors lie on the unit sphere
        # This is critical for cosine similarity and energy computation
        return F.normalize(z, p=2, dim=-1)


# ═══════════════════════════════════════════════════════════════════════
# THE ONLINE LEARNING WRAPPER
# ═══════════════════════════════════════════════════════════════════════

class BehavioralProbeEncoder:
    """Online-learned behavioral encoder.
    
    Usage:
        encoder = BehavioralProbeEncoder(output_dim=256)
        vec = encoder(probe)  # returns numpy array
        
        # After accumulating probes, train:
        encoder.train_on_pairs(pairs)
    
    The encoder starts in "warmup" mode (using hash fallback) until
    it has accumulated min_training_samples probes. Then it switches
    to the learned encoder and continues to improve.
    """
    
    def __init__(
        self,
        output_dim: int = 256,
        min_training_samples: int = 50,
        learning_rate: float = 1e-3,
        device: str = "cpu",
    ):
        self.output_dim = int(output_dim)
        self.min_training_samples = int(min_training_samples)
        self.learning_rate = float(learning_rate)
        self.device = device
        
        # The neural network
        self.model = BehavioralEncoderNet(
            input_dim=len(FEATURE_KEYS),
            hidden_dim=128,
            output_dim=output_dim,
        ).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        # Accumulated training data
        self._feature_buffer: List[np.ndarray] = []
        self._max_buffer_size = 10000
        
        # State
        self._trained = False
        self._training_count = 0
        self._last_train_time = 0.0
        
        # Hash fallback (used during warmup)
        self._hash_fallback = self._make_hash_fallback()
        
        logger.info(
            f"BehavioralProbeEncoder initialized output_dim={output_dim} "
            f"min_training_samples={min_training_samples}"
        )
    
    def _make_hash_fallback(self):
        """Create a hash-based fallback encoder (same as DefaultProbeEncoder)."""
        def encode(probe: AttackerProbe) -> np.ndarray:
            items = sorted((str(k), str(v)) for k, v in (probe.features or {}).items())
            h = 2166136261
            for k, v in items:
                for ch in f"{k}={v};":
                    h ^= ord(ch)
                    h = (h * 16777619) & 0xFFFFFFFF
            rng = np.random.default_rng(h)
            return rng.standard_normal(self.output_dim).astype(np.float32)
        return encode
    
    def __call__(self, probe: AttackerProbe) -> np.ndarray:
        """Encode a probe. Uses learned encoder if trained, else hash fallback."""
        # Extract behavioral features
        features = extract_behavioral_features(probe)
        
        # Accumulate for training
        self._feature_buffer.append(features)
        if len(self._feature_buffer) > self._max_buffer_size:
            self._feature_buffer = self._feature_buffer[-self._max_buffer_size:]
        
        # Use learned encoder if trained
        if self._trained:
            with torch.no_grad():
                x = torch.from_numpy(features).unsqueeze(0).float().to(self.device)
                z = self.model(x).cpu().numpy()[0]
            return z.astype(np.float32)
        
        # Warmup: use hash fallback
        return self._hash_fallback(probe)
    
    def encode(self, probe: AttackerProbe) -> np.ndarray:
        """Alias for __call__ (matches DefaultProbeEncoder interface)."""
        return self(probe)
    
    def train_step(self, batch_size: int = 32) -> Optional[float]:
        """One training step using contrastive learning on accumulated features.
        
        Contrastive loss: similar probes (close in feature space) should
        have close latent vectors; different probes should have distant vectors.
        
        Returns the loss value, or None if not enough data.
        """
        if len(self._feature_buffer) < self.min_training_samples:
            return None
        
        # Sample a batch
        indices = np.random.choice(len(self._feature_buffer), size=min(batch_size, len(self._feature_buffer)), replace=False)
        batch = np.stack([self._feature_buffer[i] for i in indices])
        x = torch.from_numpy(batch).float().to(self.device)
        
        # Forward pass
        z = self.model(x)
        
        # Contrastive loss: push apart random pairs
        # Use InfoNCE-style loss: each sample should be most similar to itself
        z_norm = F.normalize(z, p=2, dim=-1)
        similarity = torch.matmul(z_norm, z_norm.T)
        
        # Target: identity matrix (each sample most similar to itself)
        target = torch.arange(len(z), device=self.device)
        
        # Temperature-scaled cross-entropy
        temperature = 0.1
        logits = similarity / temperature
        loss = F.cross_entropy(logits, target)
        
        # Add a small regularization to prevent collapse
        # (encourage variance across dimensions)
        variance = z.var(dim=0).mean()
        collapse_penalty = torch.relu(0.01 - variance)
        loss = loss + 0.1 * collapse_penalty
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self._training_count += 1
        self._last_train_time = time.time()
        
        # Mark as trained once we've done enough steps
        if self._training_count >= 10 and not self._trained:
            self._trained = True
            logger.info(
                f"BehavioralProbeEncoder now TRAINED after {self._training_count} steps "
                f"({len(self._feature_buffer)} samples accumulated)"
            )
        
        return float(loss.item())
    
    def train_on_buffer(self, epochs: int = 20, batch_size: int = 32) -> Dict[str, Any]:
        """Train for multiple epochs on the accumulated buffer.
        
        Call this periodically (e.g., every 50 probes) to improve the encoder.
        """
        if len(self._feature_buffer) < self.min_training_samples:
            return {
                "status": "insufficient_data",
                "samples": len(self._feature_buffer),
                "required": self.min_training_samples,
            }
        
        losses = []
        for epoch in range(epochs):
            loss = self.train_step(batch_size)
            if loss is not None:
                losses.append(loss)
        
        result = {
            "status": "trained" if self._trained else "warming_up",
            "epochs": epochs,
            "final_loss": losses[-1] if losses else None,
            "avg_loss": float(np.mean(losses)) if losses else None,
            "samples": len(self._feature_buffer),
            "training_count": self._training_count,
            "is_trained": self._trained,
        }
        
        logger.info(
            f"BehavioralProbeEncoder training: {result['status']} "
            f"avg_loss={result.get('avg_loss', 'N/A'):.4f} "
            f"samples={result['samples']}"
        )
        
        return result
    
    def stats(self) -> Dict[str, Any]:
        """Return encoder state for diagnostics."""
        return {
            "trained": self._trained,
            "training_count": self._training_count,
            "buffer_size": len(self._feature_buffer),
            "min_training_samples": self.min_training_samples,
            "output_dim": self.output_dim,
            "last_train_time": self._last_train_time,
        }
    
    def save(self, path: str) -> None:
        """Save encoder state to disk."""
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "trained": self._trained,
            "training_count": self._training_count,
            "feature_buffer": self._feature_buffer[-1000:],  # save last 1000
        }, path)
        logger.info(f"BehavioralProbeEncoder saved to {path}")
    
    def load(self, path: str) -> bool:
        """Load encoder state from disk."""
        try:
            data = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(data["model_state"])
            self.optimizer.load_state_dict(data["optimizer_state"])
            self._trained = data["trained"]
            self._training_count = data["training_count"]
            self._feature_buffer = data.get("feature_buffer", [])
            logger.info(f"BehavioralProbeEncoder loaded from {path} trained={self._trained}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load BehavioralProbeEncoder: {e}")
            return False
