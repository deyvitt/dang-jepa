# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
probe_encoder.py — Phase 1 sequence-aware encoder.

Settled design:
  embed(probe features) -> mean-pool(last N probes) -> fixed-dim vector.

This mirrors DANGBridge's existing s_y mean-pool over activated VNIs.
Phase 2 (GRU / 1-layer Transformer over the window) is a drop-in —
same interface, same output shape, same input contract.

Categorical fields: tool_class, prior_action_class, is_attacker_suspected.
Continuous fields:  inter_probe_delay_ms, concurrency_level,
                    session_duration_sec.

The encoder is a plain nn.Module so DANGBridge.calibrate() can optimize
it jointly with the JEPA core.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════
# VOCABULARIES — categorical fields
# ═══════════════════════════════════════════════════════════════════════

TOOL_CLASSES = [
    "probe_generic",
    "sqli_exploit",
    "cmd_inject",
    "path_traversal",
    "xss",
    # Future behavioral classes — the LLM semantic layer may emit these.
    # Including them here keeps the vocab stable across the Phase 1→2
    # transition.
    "dir_enum",
    "cred_bruteforce",
    "scanner",
    "unknown",
]

PRIOR_ACTION_CLASSES = ["<none>"] + TOOL_CLASSES

_BOOL_CLASSES = ["false", "true"]


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 ENCODER — learned embedding + mean-pool
# ═══════════════════════════════════════════════════════════════════════

class LearnedProbeEncoder(nn.Module):
    """Phase 1: embed each probe's features, mean-pool over the window.

    Input: a window of N AttackerProbe dicts (the last N probes from the
           same src_ip, most recent last).
    Output: [output_dim] vector.

    The interface is identical to Phase 2's sequence encoder — Phase 2
    just swaps `_mean_pool` for a GRU / Transformer forward pass.
    """

    def __init__(
        self,
        output_dim: int = 256,
        tool_emb_dim: int = 32,
        prior_emb_dim: int = 32,
        bool_emb_dim: int = 4,
        continuous_dim: int = 8,
        window_size: int = 10,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.tool_emb_dim = int(tool_emb_dim)
        self.prior_emb_dim = int(prior_emb_dim)
        self.bool_emb_dim = int(bool_emb_dim)
        self.continuous_dim = int(continuous_dim)
        self.window_size = int(window_size)

        self.tool_embed = nn.Embedding(len(TOOL_CLASSES), tool_emb_dim)
        self.prior_embed = nn.Embedding(len(PRIOR_ACTION_CLASSES), prior_emb_dim)
        self.bool_embed = nn.Embedding(len(_BOOL_CLASSES), bool_emb_dim)

        # Continuous features: delay, concurrency, session_duration + a
        # few derived ratios. Normalized to a small fixed width so the
        # linear layer doesn't have to cope with unbounded inputs.
        self.cont_proj = nn.Linear(3, continuous_dim)

        per_probe_dim = tool_emb_dim + prior_emb_dim + bool_emb_dim + continuous_dim
        self.per_probe_proj = nn.Linear(per_probe_dim, output_dim)

        self._tool_index = {c: i for i, c in enumerate(TOOL_CLASSES)}
        self._prior_index = {c: i for i, c in enumerate(PRIOR_ACTION_CLASSES)}

    # ── per-probe embedding ──────────────────────────────────────────

    def _embed_one(self, features: Dict) -> torch.Tensor:
        """Embed a single probe's features -> [output_dim]."""
        tool_cls = str(features.get("tool_class", "unknown"))
        tool_idx = self._tool_index.get(tool_cls, self._tool_index["unknown"])
        tool_vec = self.tool_embed(
            torch.tensor(tool_idx, dtype=torch.long)
        )

        prior_cls = features.get("prior_action_class")
        if prior_cls is None:
            prior_idx = self._prior_index["<none>"]
        else:
            prior_idx = self._prior_index.get(str(prior_cls), 0)
        prior_vec = self.prior_embed(
            torch.tensor(prior_idx, dtype=torch.long)
        )

        bool_cls = "true" if features.get("is_attacker_suspected") else "false"
        bool_idx = _BOOL_CLASSES.index(bool_cls)
        bool_vec = self.bool_embed(
            torch.tensor(bool_idx, dtype=torch.long)
        )

        # Continuous features — normalized to roughly [-1, 1] so the
        # linear layer is well-conditioned. The scaling is structural
        # (the encoder assumes these fields are in their natural units);
        # it is not a behavioral constant.
        delay = float(features.get("inter_probe_delay_ms", 0) or 0)
        conc = float(features.get("concurrency_level", 0) or 0)
        sess = float(features.get("session_duration_sec", 0) or 0)
        cont_in = torch.tensor(
            [
                np.log1p(max(0.0, delay)) / 10.0,
                np.log1p(max(0.0, conc)) / 3.0,
                np.log1p(max(0.0, sess)) / 5.0,
            ],
            dtype=torch.float32,
        )
        cont_vec = self.cont_proj(cont_in)

        concat = torch.cat([tool_vec, prior_vec, bool_vec, cont_vec], dim=-1)
        return self.per_probe_proj(concat)

    # ── sequence forward ─────────────────────────────────────────────

    def forward(self, window: List[Dict]) -> torch.Tensor:
        """Embed a window of probes and mean-pool.

        window: list of probe feature dicts, most recent last.
        Returns: [output_dim] vector.
        """
        if not window:
            return torch.zeros(self.output_dim, dtype=torch.float32)

        # Take the last `window_size` probes
        window = window[-self.window_size:]
        embeddings = torch.stack([self._embed_one(f) for f in window], dim=0)
        return embeddings.mean(dim=0)

    # ── per-src_ip window bookkeeping ────────────────────────────────

    def make_window(
        self,
        all_probes: Deque[Dict],
        window_size: Optional[int] = None,
    ) -> List[Dict]:
        """Slice the last N probes from a per-src_ip deque."""
        n = window_size if window_size is not None else self.window_size
        return list(all_probes)[-n:] 

 # ════════════════════════════════════════════════════════════════════════
# WINDOWED WRAPPER — per-src_ip window bookkeeping + interface conversion
# ════════════════════════════════════════════════════════════════════════

class WindowedLearnedProbeEncoder:
    """Wraps LearnedProbeEncoder with per-src_ip window bookkeeping.
    
    Maintains a sliding window of recent probes per src_ip.
    Converts probe -> feature dict -> window -> tensor -> numpy.
    
    This wrapper provides the same interface as DefaultProbeEncoder:
    __call__(probe) -> np.ndarray
    
    The wrapper is stateful — it maintains windows across calls.
    For long-running systems, consider adding LRU eviction.
    """
    
    def __init__(
        self,
        output_dim: int = 256,
        window_size: int = 10,
        tool_emb_dim: int = 32,
        prior_emb_dim: int = 32,
        bool_emb_dim: int = 4,
        continuous_dim: int = 8,
    ):
        self.encoder = LearnedProbeEncoder(
            output_dim=output_dim,
            tool_emb_dim=tool_emb_dim,
            prior_emb_dim=prior_emb_dim,
            bool_emb_dim=bool_emb_dim,
            continuous_dim=continuous_dim,
            window_size=window_size,
        )
        self.encoder.eval()  # Inference mode
        self.output_dim = output_dim
        self.window_size = window_size
        self._windows: Dict[str, List[Dict]] = {}  # src_ip -> window
    
    def __call__(self, probe) -> np.ndarray:
        """Encode a probe -> fixed-dim vector.
        
        Maintains a per-src_ip window of recent probes.
        Returns a numpy array of shape [output_dim].
        """
        # 1. Convert probe to feature dict (duck typing — no import needed)
        features = dict(probe.features)
        
        # 2. Append to window
        src_ip = probe.src_ip
        if src_ip not in self._windows:
            self._windows[src_ip] = []
        self._windows[src_ip].append(features)
        
        # 3. Trim window
        if len(self._windows[src_ip]) > self.window_size:
            self._windows[src_ip] = self._windows[src_ip][-self.window_size:]
        
        # 4. Encode window
        window = self._windows[src_ip]
        with torch.no_grad():
            vec = self.encoder(window)
        
        # 5. Convert to numpy
        return vec.detach().cpu().numpy().astype(np.float32)
    
    def reset(self, src_ip: Optional[str] = None) -> None:
        """Reset window(s).
        
        If src_ip is None, reset all windows.
        Otherwise, reset only the window for that src_ip.
        """
        if src_ip is None:
            self._windows.clear()
        elif src_ip in self._windows:
            del self._windows[src_ip]
