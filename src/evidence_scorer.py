# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
evidence_scorer.py — evidence matching for the pending_outcomes queue.

Maps the whitepaper's Deception Tier catalogue (§3.2) to concrete
evidence patterns. Given a new incoming AttackerProbe and a pending
PendingOutcome record (what deception was served), returns:

  1.0  — Trap fired perfectly (attacker believed the lie and acted on it)
  0.7  — Tarpit engaged / Cycle induction (attacker is stuck or burning budget)
  0.3  — Suspicion / Evasion (attacker detected the deception and bailed)
  None — No evidence yet (leave pending)

Design notes:
  - The scorer is a pure function: (new_probe, record) -> Optional[float].
    No state, no I/O, no side effects. Easy to unit-test.
  - `record.extras` must carry the trap artifacts (trap_type, honeytoken_id,
    fake_cve_id, ...). The Deception Tier populates these when it serves
    the trap. The scorer relies entirely on them.
  - Thresholds (delay_ms > 5000, session_dur > 60, delay_ms < 100) are
    MVP placeholders. Eventually BRAIN's AdaptiveParameter machinery
    learns the estate's baseline latency. For now, reasonable estimates.
  - The 0.3 nuance: "suspicion" means the specific trap failed to deceive
    (so its retrograde efficacy weight decreases), but the system succeeded
    in detecting a sophisticated attacker (which feeds JEPA's surprise
    detection). The bridge passes 0.3 to BRAIN, which penalizes that trap's
    weight without crashing the global JEPA energy.
"""

from __future__ import annotations

import logging
from typing import Optional

from .parser import AttackerProbe
from .pending_outcomes import PendingOutcome


# ═══════════════════════════════════════════════════════════════════════
# SCORER
# ═══════════════════════════════════════════════════════════════════════

def score_evidence(
    new_probe: AttackerProbe,
    record: PendingOutcome,
    logger: Optional[logging.Logger] = None,
) -> Optional[float]:
    """Compare a new incoming probe against a pending deception record.

    Returns:
      1.0  — trap fired perfectly
      0.7  — tarpit engaged / cycle induction
      0.3  — suspicion / evasion
      None — no evidence yet (leave pending)
    """
    trap_type = record.extras.get("trap_type")
    if not trap_type:
        return None

    # ── 1. HONEYTOKENS (fake credentials, canary URLs) ──────────────
    if trap_type == "honeytoken":
        honeytoken_id = record.extras.get("honeytoken_id")
        payload = str(new_probe.features.get("payload_signature", "") or "")
        path = str(new_probe.features.get("path", "") or "")
        if honeytoken_id and (honeytoken_id in payload or honeytoken_id in path):
            return 1.0
        return None

    # ── 2. TARPITS (slow responses, rabbit holes) ───────────────────
    if trap_type == "tarpit":
        delay_ms = float(new_probe.features.get("inter_probe_delay_ms", 0) or 0)
        session_dur = float(new_probe.features.get("session_duration_sec", 0) or 0)
        if delay_ms > 5000 or session_dur > 60:
            return 0.7
        return None

    # ── 3. DECOY SERVICES / CONTRADICTORY ASSETS ────────────────────
    if trap_type == "decoy_service":
        fake_cve = record.extras.get("fake_cve_id")
        payload = str(new_probe.features.get("payload_signature", "") or "")

        # Sub-case A: they tried to exploit the fake CVE -> believed the lie
        if fake_cve and fake_cve in payload:
            return 1.0

        # Sub-case B: they hit the decoy and immediately disconnected/pivoted
        delay_ms = float(new_probe.features.get("inter_probe_delay_ms", 0) or 0)
        if delay_ms < 100:
            return 0.3  # suspicion — trap didn't deceive, but detection succeeded

        return None

    # ── 4. CYCLE INDUCTION (failed routes look like partial success) ─
    if trap_type == "cycle_induction":
        same_target = (new_probe.target_asset == record.extras.get("target_asset"))
        same_tool = (
            new_probe.features.get("tool_class")
            == record.extras.get("original_tool_class")
        )
        if same_target and same_tool:
            return 0.7
        return None

    # ── 5. PLAYWRIGHT HONEYPOT (browser-based recon) ────────────────
    if trap_type == "playwright_honeypot":
        # Check if the attacker interacted with the fake form
        payload = str(new_probe.features.get("payload_signature", "") or "")
        path = str(new_probe.features.get("path", "") or "")
        honeypot_id = record.extras.get("honeypot_id", "")
        
        # If they submitted credentials to the fake form → believed the lie
        if honeypot_id and ("/api/v1/internal/auth" in path or "fake_sess_" in payload):
            return 1.0
        
        # If they're still interacting with the honeypot (multiple requests) → engaged
        delay_ms = float(new_probe.features.get("inter_probe_delay_ms", 0) or 0)
        if delay_ms > 1000:  # They're taking time to fill out the form
            return 0.7
        
        return None

    # Unknown trap type — leave pending rather than guess
    if logger is not None:
        logger.debug(
            "Unknown trap_type — leaving pending",
            probe_id=record.probe_id,
            trap_type=trap_type,
        )
    return None
    

# ═══════════════════════════════════════════════════════════════════════
# ADAPTER FOR QUEUE.resolve_by_src_ip
# ═══════════════════════════════════════════════════════════════════════

def make_score_fn(new_probe: AttackerProbe, logger: Optional[logging.Logger] = None):
    """Build a score_fn suitable for PendingOutcomeQueue.resolve_by_src_ip.

    The queue's resolve_by_src_ip expects score_fn(record) -> Optional[float].
    This adapter closes over the new_probe so the scorer sees both sides.
    """
    def _score_fn(record: PendingOutcome) -> Optional[float]:
        return score_evidence(new_probe, record, logger=logger)
    return _score_fn
