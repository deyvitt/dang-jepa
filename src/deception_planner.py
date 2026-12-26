# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
deception_planner.py — DANG's inline tactic selector.

Reads TurnResult (outcome, energy, collapse_flag), adjusts per-trap
efficacy weights, writes back to TreeRootMesh.

This is NOT BRAIN's soul.py. BRAIN's soul.py is a background
metacognitive daemon that observes mesh state out-of-band. This module
is DANG's inline decision layer inside the DANG turn loop.

Boundary:
  - DANG's turn loop (DANGBridge.ingest_probe) calls this module.
  - This module writes to TreeRootMesh (VNI fields, synapse updates,
    AdaptiveParameter observations).
  - BRAIN's soul.py observes those mesh writes from afar as part of
    its normal attractor modeling.
  - Neither module imports the other. They share only the mesh.

Do not add an import of brain.soul here. Do not call soul.tick() from
DANGBridge.ingest_probe. The boundary is intentional.

Design:
  - DeceptionPlanner is stateless. It reads weights from the mesh,
    observes outcomes, writes updated weights back to the mesh.
  - The per-trap weights live on the mesh as
    mesh._trap_efficacy_params: Dict[str, AdaptiveParameter],
    keyed by trap_type string.
  - The mesh is the system of record (whitepaper §3.4: "Cumulative
    Memory (BRAIN) ... deception-efficacy weights"). The planner is
    just the logic that updates it.
  - First draft: weight adjustment only. The learned weights are NOT
    yet wired into DeceptionEngine._select_trap_type (which still
    rotates). That wiring is the second draft, after we prove the
    learning signal works.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

try:
    from brain.core.types import AdaptiveParameter
    BRAIN_AVAILABLE = True
except ImportError:
    BRAIN_AVAILABLE = False
    from src.brain_interface import MockAdaptiveParameter as AdaptiveParameter

# ═══════════════════════════════════════════════════════════════════════
# TRAP TYPES — must match DeceptionEngine.TRAP_TYPES
# ═══════════════════════════════════════════════════════════════════════

KNOWN_TRAP_TYPES = [
    "honeytoken",
    "tarpit",
    "decoy_service",
    "cycle_induction",
]


# ═══════════════════════════════════════════════════════════════════════
# DECEPTION PLANNER
# ═══════════════════════════════════════════════════════════════════════

class DeceptionPlanner:
    """DANG's inline tactic selector — per-trap efficacy weight updates.

    Stateless. All state lives on the mesh as
    `mesh._trap_efficacy_params: Dict[str, AdaptiveParameter]`.
    """

    def __init__(self, mesh, logger: Optional[logging.Logger] = None):
        self.mesh = mesh
        self.logger = logger or logging.getLogger("dang.deception_planner")

        # Ensure the mesh has the trap-efficacy params dict.
        # mesh=None is tolerated: the planner stores weights on itself
        # instead of on the mesh. This is the no-BRAIN fallback path.
        if self.mesh is None:
            if not hasattr(self, "_trap_efficacy_params"):
                self._trap_efficacy_params = {}
            self._params_store = self._trap_efficacy_params
        else:
            if not hasattr(self.mesh, "_trap_efficacy_params"):
                self.mesh._trap_efficacy_params = {}
            self._params_store = self.mesh._trap_efficacy_params
        self._ensure_trap_params()

    # ── initialization ───────────────────────────────────────────────

    def _ensure_trap_params(self) -> None:
        """Initialize per-trap AdaptiveParameters on the mesh if missing.

        Each trap_type gets one AdaptiveParameter seeded at 1.0 (uniform
        prior — no trap is preferred before we have evidence). The
        AdaptiveParameter machinery learns from outcome observations.
        """
        for trap_type in KNOWN_TRAP_TYPES:
            if trap_type not in self._params_store:
                self._params_store[trap_type] = AdaptiveParameter(
                    f"trap_efficacy_{trap_type}",
                    "separation",
                    0.1,       # min_value
                    10.0,      # max_value
                    1.0,       # initial_guess — uniform prior
                    0.5,       # seed_weight
                )
                self.logger.debug(
                    "Trap efficacy param created",
                    trap_type=trap_type,
                )

    # ── outcome observation ──────────────────────────────────────────

    def observe_outcome(
        self,
        trap_type: Optional[str],
        outcome: Optional[float],
    ) -> None:
        """Adjust the per-trap efficacy weight based on the outcome.

        outcome=1.0 (trap fired)       -> strengthen the weight
        outcome=0.7 (tarpit engaged)   -> strengthen the weight
        outcome=0.3 (suspicion/evasion)-> weaken the weight
        outcome=None (silent)          -> no update

        The AdaptiveParameter machinery handles the reinforcement logic —
        this method just routes the observation to the right parameter.
        """
        if outcome is None:
            return
        if not trap_type:
            self.logger.debug(
                "observe_outcome: no trap_type — skipping",
                outcome=outcome,
            )
            return
        param = self._params_store.get(trap_type)
        if param is None:
            self.logger.warning(
                "observe_outcome: unknown trap_type — skipping",
                trap_type=trap_type,
                outcome=outcome,
            )
            return

        # The AdaptiveParameter observes the current weight as `value`
        # and the outcome as the teaching signal. Over many outcomes,
        # the parameter drifts toward the weight that correlates with
        # good outcomes.
        param.observe(value=float(param.value), outcome=float(outcome))
        self.logger.debug(
            "Trap efficacy updated",
            trap_type=trap_type,
            outcome=outcome,
            new_weight=round(float(param.value), 3),
        )

    # ── inspection ───────────────────────────────────────────────────

    def get_weights(self) -> Dict[str, float]:
        """Return the current per-trap efficacy weights."""
        return {
            trap_type: float(param.value)
            for trap_type, param in self._params_store.items()
        }

    def get_weight(self, trap_type: str) -> Optional[float]:
        """Return the current weight for one trap type, or None."""
        param = self._params_store.get(trap_type)
        if param is None:
            return None
        return float(param.value)

    def stats(self) -> Dict[str, Any]:
        return {
            "weights": self.get_weights(),
            "n_trap_types": len(self._params_store),
        }
