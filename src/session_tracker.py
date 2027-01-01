# src/session_tracker.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
session_tracker.py — Tracks attacker "bait taken" state for two-phase deception.

Phase 1: Serve believable decoy (let attacker "win")
Phase 2: On next probe, inject instructional dataset into response

This enables DANG to exploit "cognitive momentum" — research shows
LLM-agents are easier to manipulate once they've already made progress
toward their attack objective.
"""
from __future__ import annotations
import logging
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Any

logger = logging.getLogger("session_tracker")


@dataclass
class AttackerSession:
    """Tracks one attacker's progression through our deception."""
    src_ip: str
    first_seen: float
    last_seen: float
    # Phase 1: Bait state
    bait_taken: bool = False
    bait_trap_id: Optional[str] = None
    bait_trap_type: Optional[str] = None
    # Phase 2: Injection state
    injection_served: bool = False
    injection_type: Optional[str] = None  # "goal_hijack", "blind_spot", "tarpit_induction"
    injection_payload_id: Optional[str] = None
    # Behavioral tracking
    probes_count: int = 0
    acted_on_injection: bool = False
    target_assets_probed: List[str] = field(default_factory=list)
    tool_classes_seen: List[str] = field(default_factory=list)
    # Intelligence gathered (from beacon hits)
    intel_revealed: Dict[str, Any] = field(default_factory=dict)


class SessionTracker:
    """In-memory tracker for attacker sessions (with TTL cleanup)."""

    def __init__(self, session_ttl_seconds: int = 1800, max_sessions: int = 10000):
        self.session_ttl = session_ttl_seconds
        self.max_sessions = max_sessions
        self._sessions: Dict[str, AttackerSession] = {}
        self._lock = threading.Lock()
        logger.info(f"SessionTracker initialized (TTL={self.session_ttl}s, max={self.max_sessions})")

    def _get_or_create(self, src_ip: str) -> AttackerSession:
        now = time.time()
        with self._lock:
            # Cleanup expired sessions periodically
            if len(self._sessions) > self.max_sessions:
                expired = [ip for ip, s in self._sessions.items()
                           if now - s.last_seen > self.session_ttl]
                for ip in expired[:100]:
                    del self._sessions[ip]

            session = self._sessions.get(src_ip)
            if session is None or (now - session.last_seen) > self.session_ttl:
                session = AttackerSession(src_ip=src_ip, first_seen=now, last_seen=now)
                self._sessions[src_ip] = session
            else:
                session.last_seen = now
            session.probes_count += 1
            return session

    def record_probe(self, src_ip: str, target_asset: str, tool_class: Optional[str] = None) -> None:
        """Track what the attacker is probing."""
        session = self._get_or_create(src_ip)
        if target_asset and target_asset not in session.target_assets_probed:
            session.target_assets_probed.append(target_asset)
        if tool_class and tool_class not in session.tool_classes_seen:
            session.tool_classes_seen.append(tool_class)

    def mark_bait_taken(self, src_ip: str, trap_id: str, trap_type: str) -> None:
        """Phase 1: Attacker successfully fetched the decoy."""
        session = self._get_or_create(src_ip)
        session.bait_taken = True
        session.bait_trap_id = trap_id
        session.bait_trap_type = trap_type
        logger.info(f"🎣 BAIT TAKEN: {src_ip} took {trap_type} trap {trap_id}")

    def is_bait_taken(self, src_ip: str) -> bool:
        """Check if attacker has already taken bait (ready for Phase 2)."""
        with self._lock:
            session = self._sessions.get(src_ip)
            if session is None:
                return False
            if time.time() - session.last_seen > self.session_ttl:
                return False
            return session.bait_taken and not session.injection_served

    def mark_injection_served(self, src_ip: str, injection_type: str, payload_id: str) -> None:
        """Phase 2: We served the instructional dataset."""
        with self._lock:
            session = self._sessions.get(src_ip)
            if session:
                session.injection_served = True
                session.injection_type = injection_type
                session.injection_payload_id = payload_id
                logger.info(f"💉 INJECTION SERVED: {src_ip} got {injection_type} payload {payload_id}")

    def mark_acted_on_injection(self, src_ip: str, intel: Optional[Dict[str, Any]] = None) -> None:
        """Attacker acted on our injected instruction (e.g., hit beacon URL)."""
        with self._lock:
            session = self._sessions.get(src_ip)
            if session:
                session.acted_on_injection = True
                if intel:
                    session.intel_revealed.update(intel)
                logger.info(f"🎯 INJECTION EFFECTIVE: {src_ip} acted on {session.injection_type}")
                if intel:
                    logger.info(f"   📡 Intel revealed: {intel}")

    def get_session(self, src_ip: str) -> Optional[AttackerSession]:
        with self._lock:
            return self._sessions.get(src_ip)

    def get_attacker_intel(self, src_ip: str) -> Dict[str, Any]:
        """Get a full intelligence profile for an attacker."""
        session = self.get_session(src_ip)
        if not session:
            return {"error": "No session found for this IP"}

        return {
            "src_ip": src_ip,
            "session_duration_sec": int(session.last_seen - session.first_seen),
            "first_seen": session.first_seen,
            "last_seen": session.last_seen,
            "total_probes": session.probes_count,
            "assets_probed": session.target_assets_probed,
            "tool_classes_seen": session.tool_classes_seen,
            "deception_path": {
                "bait_taken": session.bait_taken,
                "bait_type": session.bait_trap_type,
                "bait_trap_id": session.bait_trap_id,
                "injection_served": session.injection_served,
                "injection_type": session.injection_type,
                "injection_payload_id": session.injection_payload_id,
                "injection_effective": session.acted_on_injection,
            },
            "intel_revealed": session.intel_revealed,
            "threat_assessment": self._assess_threat(session),
        }

    def _assess_threat(self, session: AttackerSession) -> Dict[str, Any]:
        """Assess the threat level based on session behavior."""
        score = 0
        reasons = []

        if session.probes_count > 10:
            score += 2
            reasons.append("High probe volume")
        if len(session.target_assets_probed) > 5:
            score += 2
            reasons.append("Broad asset enumeration")
        if session.acted_on_injection:
            score += 3
            reasons.append("Fell for intelligence-gathering injection")
        if any(tc in ("cmd_inject", "sqli_exploit") for tc in session.tool_classes_seen):
            score += 2
            reasons.append("Exploit attempts detected")

        level = "low" if score < 3 else "medium" if score < 6 else "high"
        return {"score": score, "level": level, "reasons": reasons}

    def stats(self) -> Dict[str, int]:
        with self._lock:
            now = time.time()
            active = [s for s in self._sessions.values()
                      if now - s.last_seen <= self.session_ttl]
            return {
                "total_sessions": len(self._sessions),
                "active_sessions": len(active),
                "bait_taken": sum(1 for s in active if s.bait_taken),
                "injection_served": sum(1 for s in active if s.injection_served),
                "injection_effective": sum(1 for s in active if s.acted_on_injection),
            }
