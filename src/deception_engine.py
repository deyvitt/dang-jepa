# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
deception_engine.py — Deception Tier (Nullifier) skeleton.

The Deception Tier decides WHAT deception (if any) to serve to a given
probe. It is the action space that clears the interface-gate for the
learned tactic selector (DeceptionPlanner).

This is a SKELETON:
  - apply_deception() picks a trap type and generates the extras that
    evidence_scorer.score_evidence reads later.
  - The actual injection (decoy service, tarpit delay, banner) is
    MOCKED — this module returns what the injection layer should do,
    not the side effect itself.
  - The injection layer (HTTP proxy / nginx / iptables hook) is a
    separate future module that consumes the DeceptionPlan.

Interface:
    DeceptionEngine(scope_gate, logger=...)
    apply_deception(probe) -> DeceptionPlan(trap_id, trap_type, extras)

The three gates:
  1. scope_gate.is_attacker_suspected(src_ip, target) must be True.
     Double-gate: the parser also checks, but the deception engine
     re-checks — a probe that reached this module must be authorized
     for deception, not just "worth processing."
  2. probe.features["is_attacker_suspected"] must be True (belt-and-
     suspenders; the scope gate already checked).
  3. The trap type chosen must be valid (one of TRAP_TYPES).
"""

from __future__ import annotations

import logging
import time
import uuid
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Import the ScopeGate Protocol from pending_outcomes.
try:
    from src.pending_outcomes import ScopeGate, AlwaysFalseGate
except ImportError:
    from typing import Protocol, runtime_checkable
    @runtime_checkable
    class ScopeGate(Protocol):
        def is_attacker_suspected(self, src_ip: str, target_asset: str) -> bool: ...
    class AlwaysFalseGate:
        def is_attacker_suspected(self, src_ip: str, target_asset: str) -> bool:
            return False


# ═══════════════════════════════════════════════════════════════════════
# TRAP TYPES — the whitepaper §3.2 catalogue
# ═══════════════════════════════════════════════════════════════════════

TRAP_TYPES = [
    "honeytoken",
    "tarpit",
    "decoy_service",
    "cycle_induction",
    "contradictory_asset",   # banner mismatch — future
    "false_confirmation",    # fake vuln confirm — future
]


@dataclass
class DeceptionPlan:
    """What the Deception Tier decided to serve for this probe.

    trap_id       — unique id of the trap instance; fed to the pending
                    queue so resolve-by-src_ip can find it later.
    trap_type     — one of TRAP_TYPES. Must be set: evidence_scorer
                    reads record.extras["trap_type"] first and bails
                    if it's missing.
    extras        — the artifacts the scorer will read:
                      honeytoken      -> {"honeytoken_id": "ht_..."}
                      tarpit          -> {"tarpit_delay_ms": 5000}
                      decoy_service   -> {"fake_cve_id": "CVE-...", "fake_version": "..."}
                      cycle_induction -> {"target_asset": ..., "original_tool_class": ...}
                    Every plan also has extras["trap_type"] = trap_type.
    """
    trap_id: Optional[str] = None
    trap_type: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════
# DECEPTION ENGINE
# ═══════════════════════════════════════════════════════════════════════

class DeceptionEngine:
    """Decides what deception to serve for a probe.

    The MVP is a simple tactic selector — it rotates through the trap
    types. The real selector will be the DeceptionPlanner (the learned
    per-trap efficacy weights), which replaces this rotation in the
    second draft.
    """

    def __init__(
        self,
        scope_gate: ScopeGate,
        planner: Optional[Any] = None,
        logger: Optional[logging.Logger] = None,
        tactic_rotation: Optional[List[str]] = None,
        fake_cve_pool: Optional[List[str]] = None,
    ):
        self.planner = planner
        self.scope_gate = scope_gate
        self.logger = logger or logging.getLogger("dang.deception")
        # Default: rotate through the four MVP trap types. The planner
        # will replace this with a learned selection later.
        self._tactic_rotation = tactic_rotation or [
            "honeytoken",
            "tarpit",
            "decoy_service",
            "cycle_induction",
        ]
        self._rotation_index = 0
        # Pool of fake CVE ids for decoy_service traps. The real pool
        # is the Service-to-Weakness Associations from the whitepaper
        # §6.2 knowledge equipping.
        self._fake_cve_pool = fake_cve_pool or [
            "CVE-2024-1234",
            "CVE-2023-44487",
            "CVE-2022-40684",
            "CVE-2024-23897",
        ]

    # ── the main entry point ─────────────────────────────────────────

    def apply_deception(self, probe) -> DeceptionPlan:
        """Decide what deception (if any) to serve for this probe.

        Returns a DeceptionPlan. If the scope gate says no, or the probe
        is not attacker-suspected, returns DeceptionPlan(trap_id=None,
        trap_type=None, extras={}) — the caller must NOT enqueue.
        """
        # ── Gate 1: scope gate (authoritative) ──
        try:
            is_suspected = self.scope_gate.is_attacker_suspected(
                probe.src_ip, probe.target_asset,
            )
        except Exception as e:
            self.logger.warning("scope_gate failed", error=str(e))
            return DeceptionPlan()
        if not is_suspected:
            self.logger.debug(
                "Scope gate: probe not attacker-suspected — no deception",
                probe_id=probe.probe_id,
                src_ip=probe.src_ip,
            )
            return DeceptionPlan()

        # ── Gate 2: probe's own flag (belt-and-suspenders) ──
        if not bool(probe.features.get("is_attacker_suspected", False)):
            self.logger.debug(
                "Probe flag: not attacker-suspected — no deception",
                probe_id=probe.probe_id,
            )
            return DeceptionPlan()

        # ── Gate 3: pick a trap type ──
        trap_type = self._select_trap_type(probe)
        if trap_type not in TRAP_TYPES:
            self.logger.warning(
                "Selected invalid trap type — no deception",
                trap_type=trap_type,
            )
            return DeceptionPlan()

        # ── Generate the extras for the selected trap type ──
        extras = self._generate_extras(trap_type, probe)
        if "trap_type" not in extras:
            extras["trap_type"] = trap_type

        trap_id = f"trap_{trap_type}_{uuid.uuid4().hex[:8]}"
        plan = DeceptionPlan(
            trap_id=trap_id,
            trap_type=trap_type,
            extras=extras,
        )
        self.logger.info(
            "Deception plan issued",
            probe_id=probe.probe_id,
            trap_id=trap_id,
            trap_type=trap_type,
            extras_keys=sorted(extras.keys()),
        )
        return plan

    # ── tactic selection (MVP: simple rotation) ──────────────────────
    
    def _select_trap_type(self, probe) -> str:
        """Pick a trap type. If a planner is attached, use its learned weights.
        Otherwise, fall back to rotation (MVP)."""
        if self.planner is not None:
            weights = self.planner.get_weights()
            if weights:
                # Weighted random selection (softmax-style)
                trap_types = list(weights.keys())
                w = np.array([weights[t] for t in trap_types], dtype=np.float32)
                w = w / (w.sum() + 1e-8)
                return str(np.random.choice(trap_types, p=w))
        
        # Fallback: rotation
        n = len(self._tactic_rotation)
        if n == 0:
            return "honeytoken"
        trap_type = self._tactic_rotation[self._rotation_index % n]
        self._rotation_index += 1
        return trap_type

    # ── extras generation (MVP: mock artifacts) ──────────────────────

    def _generate_extras(self, trap_type: str, probe) -> Dict[str, Any]:
        """Generate the extras dict for the selected trap type.

        KEY NAMES MUST MATCH evidence_scorer.score_evidence:

          honeytoken      -> {"honeytoken_id": "ht_..."}
          tarpit          -> {"tarpit_delay_ms": 5000}
          decoy_service   -> {"fake_cve_id": "CVE-...", "fake_version": "..."}
          cycle_induction -> {"target_asset": probe.target_asset,
                              "original_tool_class": probe.features.get("tool_class")}

        Every extras also has extras["trap_type"] = trap_type.
        """
        if trap_type == "honeytoken":
            return {
                "trap_type": "honeytoken",
                "honeytoken_id": f"ht_{uuid.uuid4().hex[:12]}",
                "honeytoken_kind": "fake_api_key",
            }

        if trap_type == "tarpit":
            return {
                "trap_type": "tarpit",
                "tarpit_delay_ms": 5000,
            }

        if trap_type == "decoy_service":
            return {
                "trap_type": "decoy_service",
                "fake_cve_id": self._pick_fake_cve(),
                "fake_version": "1.0.1",
            }

        if trap_type == "cycle_induction":
            return {
                "trap_type": "cycle_induction",
                "target_asset": probe.target_asset,
                "original_tool_class": probe.features.get("tool_class"),
            }

        # Fallback for future trap types
        return {"trap_type": trap_type}

    def _pick_fake_cve(self) -> str:
        """Pick a fake CVE id from the pool, cycling."""
        pool = self._fake_cve_pool
        if not pool:
            return "CVE-2024-0000"
        return pool[self._rotation_index % len(pool)]

    # ── lifecycle ────────────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        return {
            "rotation_index": self._rotation_index,
            "tactic_rotation": list(self._tactic_rotation),
            "fake_cve_pool_size": len(self._fake_cve_pool),
        }
