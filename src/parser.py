# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
parser.py — raw HTTP log -> AttackerProbe (dumb parser, MVP).

Scope (settled):
  - Emit raw parsed fields.
  - Apply regex ONLY for unambiguous, high-confidence payload attacks:
    SQLi, XSS, cmd injection, path traversal.
  - Everything else -> tool_class = "probe_generic".
  - Behavioral classification (dir_enum, cred_bruteforce, scanner, ...)
    is delegated to the LLM semantic layer (whitepaper §6.2).
  - `is_attacker_suspected` is passed through from the gate
    (Scope Registry / WAF / IDS). If False, the probe is logged for
    baseline metrics but excluded from BRAIN/JEPA learning and the
    Deception Tier (whitepaper §4.1, §4.2).

Not in scope here:
  - LLM semantic classification (later).
  - pending_outcomes queue (next deliverable).
  - outcome_fn (after the queue).
  - Phase 1 encoder (separate module — probe_encoder.py).
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════════════════════
# ATTACKER PROBE
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class AttackerProbe:
    """One observed attacker action — the behavioral fingerprint."""
    probe_id: str
    timestamp: float
    src_ip: str
    target_asset: str
    features: Dict[str, Any] = field(default_factory=dict)
    synapse_keys: List[Tuple[str, str]] = field(default_factory=list)
    user_id: str = "attacker"
    session_id: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════
# HIGH-CONFIDENCE PAYLOAD PATTERNS (only these; nothing behavioral)
# ═══════════════════════════════════════════════════════════════════════

# Order matters: more specific patterns first.
_PAYLOAD_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("sqli_exploit", re.compile(
        r"(union\s+select|or\s+1\s*=\s*1|'\s*--|sleep\s*\(|benchmark\s*\(|"
        r"information_schema|xp_cmdshell|waitfor\s+delay)",
        re.IGNORECASE,
    )),
    ("cmd_inject", re.compile(
        r"(;\s*(?:cat|ls|id|whoami|uname|curl|wget)\b|"
        r"\$\(|\|\s*(?:cat|ls|id|whoami)\b|`[^`]+`)",
        re.IGNORECASE,
    )),
    ("path_traversal", re.compile(
        r"(\.\./|\.\.%2f|%2e%2e/|/etc/passwd|win\.ini)",
        re.IGNORECASE,
    )),
    ("xss", re.compile(
        r"(<script|javascript:|onerror\s*=|onload\s*=|alert\s*\()",
        re.IGNORECASE,
    )),
]

_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)
_PAYLOAD_KEYWORDS = (
    "union", "select", "sleep", "benchmark", "information_schema",
    "xp_cmdshell", "passwd", "etc/passwd", "cmd", "exec", "eval",
    "script", "onerror", "localhost", "127.0.0.1",
)


# ═══════════════════════════════════════════════════════════════════════
# PER-SRC_IP SESSION STATE
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class _SessionState:
    first_seen: float
    last_probe_ts: float
    last_tool_class: Optional[str]
    recent_timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=32))


# ═══════════════════════════════════════════════════════════════════════
# PARSER
# ═══════════════════════════════════════════════════════════════════════

class ProbeParser:
    """Raw HTTP log -> AttackerProbe.

    The parser is deliberately dumb. Behavioral classification is the
    LLM semantic layer's job. `is_attacker_suspected` is passed through
    from the gate (Scope Registry / WAF / IDS) — it is NOT derived here.
    """

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        session_timeout_sec: float = 300.0,
        concurrency_window_sec: float = 5.0,
        max_sessions: int = 10000,
    ):
        self.logger = logger or logging.getLogger("dang.parser")
        self.session_timeout_sec = float(session_timeout_sec)
        self.concurrency_window_sec = float(concurrency_window_sec)
        self.max_sessions = int(max_sessions)
        self._sessions: Dict[str, _SessionState] = {}
        self._probe_counter = 0

    # ── public API ───────────────────────────────────────────────────

    def parse(
        self,
        raw: Dict[str, Any],
        is_attacker_suspected: bool = False,
    ) -> Optional[AttackerProbe]:
        """Parse one raw log record into an AttackerProbe.

        `is_attacker_suspected` must be passed in from the gate
        (Scope Registry / WAF / IDS). Default False — the probe is
        logged for baseline metrics but excluded from BRAIN/JEPA
        learning and the Deception Tier.

        Returns None if required fields are missing.
        """
        try:
            src_ip = str(raw.get("src_ip") or "").strip()
            target = str(raw.get("target_asset") or raw.get("path") or "").strip()
            if not src_ip:
                self.logger.warning("Probe missing src_ip — skipping")
                return None

            ts = self._extract_timestamp(raw)
            if ts is None:
                ts = time.time()

            # High-confidence payload classification only
            tool_class = self._classify_payload(raw)
            payload_sig = self._extract_payload_signature(raw)

            state = self._get_session_state(src_ip, ts)

            # Cadence: time since previous probe from same src_ip
            if state.last_probe_ts > 0:
                inter_probe_delay_ms = int(max(0.0, (ts - state.last_probe_ts) * 1000.0))
            else:
                inter_probe_delay_ms = -1  # first probe

            # Concurrency: probes from this src_ip in the window
            state.recent_timestamps.append(ts)
            cutoff = ts - self.concurrency_window_sec
            recent_count = sum(1 for t in state.recent_timestamps if t >= cutoff)

            prior_action = state.last_tool_class
            session_duration_sec = int(max(0.0, ts - state.first_seen))

            state.last_probe_ts = ts
            state.last_tool_class = tool_class

            self._probe_counter += 1
            probe_id = f"probe_{self._probe_counter}_{int(ts * 1000)}"

            features: Dict[str, Any] = {
                # ── Settled minimal schema ──
                "tool_class": tool_class,
                "payload_signature": payload_sig,
                "inter_probe_delay_ms": inter_probe_delay_ms,
                "concurrency_level": recent_count,
                "prior_action_class": prior_action,
                "session_duration_sec": session_duration_sec,
                "is_attacker_suspected": bool(is_attacker_suspected),
                # ── Raw parsed fields (kept for the LLM semantic layer) ──
                "http_method": str(raw.get("method", "")).upper(),
                "path": str(raw.get("path", "")),
                "query": str(raw.get("query", "")),
                "status_code": raw.get("status"),
                "user_agent": str((raw.get("headers") or {}).get("User-Agent", "")),
            }

            synapse_keys = self._build_synapse_keys(src_ip, target, tool_class)

            return AttackerProbe(
                probe_id=probe_id,
                timestamp=ts,
                src_ip=src_ip,
                target_asset=target,
                features=features,
                synapse_keys=synapse_keys,
                user_id=f"attacker_{src_ip}",
            )
        except Exception as e:
            self.logger.error("Probe parse failed", error=str(e))
            return None

    # ── classification ───────────────────────────────────────────────

    def _classify_payload(self, raw: Dict[str, Any]) -> str:
        """High-confidence payload regex only.

        Returns one of: sqli_exploit, cmd_inject, path_traversal, xss,
        or probe_generic. Behavioral classes (dir_enum, cred_bruteforce,
        scanner, ...) are NOT produced here — the LLM semantic layer
        handles them.
        """
        blob = self._concatenate_for_match(raw)
        if not blob:
            return "probe_generic"
        for label, pat in _PAYLOAD_PATTERNS:
            if pat.search(blob):
                return label
        return "probe_generic"

    def _concatenate_for_match(self, raw: Dict[str, Any]) -> str:
        parts = [
            str(raw.get("path", "")),
            str(raw.get("body", "")),
            str(raw.get("query", "")),
        ]
        headers = raw.get("headers") or {}
        if isinstance(headers, dict):
            for v in headers.values():
                parts.append(str(v))
        return " ".join(p for p in parts if p)

    def _extract_payload_signature(self, raw: Dict[str, Any]) -> str:
        blob = self._concatenate_for_match(raw)
        if not blob:
            return ""
        m = _CVE_RE.search(blob)
        if m:
            return m.group(0).upper()
        lower = blob.lower()
        for kw in _PAYLOAD_KEYWORDS:
            if kw in lower:
                return kw
        return ""

    # ── session state ────────────────────────────────────────────────

    def _get_session_state(self, src_ip: str, ts: float) -> _SessionState:
        state = self._sessions.get(src_ip)
        if state is not None and (ts - state.last_probe_ts) > self.session_timeout_sec:
            state = None
        if state is None:
            if len(self._sessions) >= self.max_sessions:
                oldest_ip = min(
                    self._sessions.items(),
                    key=lambda kv: kv[1].last_probe_ts,
                )[0]
                self._sessions.pop(oldest_ip, None)
            state = _SessionState(
                first_seen=ts,
                last_probe_ts=0.0,
                last_tool_class=None,
            )
            self._sessions[src_ip] = state
        return state

    # ── synapse keys ─────────────────────────────────────────────────

    def _build_synapse_keys(
        self, src_ip: str, target: str, tool_class: str,
    ) -> List[Tuple[str, str]]:
        keys: List[Tuple[str, str]] = []
        if src_ip and target:
            keys.append((src_ip, target))
        if target and tool_class:
            keys.append((target, tool_class))
        return keys

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _extract_timestamp(raw: Dict[str, Any]) -> Optional[float]:
        ts = raw.get("timestamp") or raw.get("time") or raw.get("ts")
        if ts is None:
            return None
        if isinstance(ts, (int, float)):
            return float(ts)
        try:
            return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp()
        except Exception:
            return None

    # ── lifecycle ────────────────────────────────────────────────────

    def reset(self) -> None:
        self._sessions.clear()
        self._probe_counter = 0

    def stats(self) -> Dict[str, Any]:
        return {
            "n_sessions": len(self._sessions),
            "probes_parsed": self._probe_counter,
        }
