# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
pending_outcomes.py — delayed outcome queue for DANG.

The design contract:
  - Storage: keyed by probe_id. Stores probe_id, src_ip, timestamp,
    trap_id, ttl_sec.
  - Resolution trigger: when a new probe arrives, the bridge checks the
    queue for pending probes from the same src_ip. If the new probe
    contains evidence, resolve_outcome(probe_id_A, score) is called.
  - TTL cleanup: a probe sitting longer than ttl_sec auto-resolves with
    None (ambiguous) and is purged.

This module is the QUEUE STRUCTURE and the INTERFACE only. The
evidence-matching rules (how we know a honeytoken was used) are wired
in a later iteration.

Also defines the ScopeGate Protocol — the interface the parser calls
for `is_attacker_suspected`. Production implementations:
  - WAFWebhookGate
  - ScopeRegistryGate (authorized red teams -> False)
  - RateLimitGate
For MVP / synthetic testing, pass `is_attacker_suspected=True`.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable


# ═══════════════════════════════════════════════════════════════════════
# SCOPE GATE — the interface the parser calls
# ═══════════════════════════════════════════════════════════════════════

@runtime_checkable
class ScopeGate(Protocol):
    """Decides whether a src_ip is an attacker for this target.

    Implementations:
      - WAFWebhookGate    — query the WAF for an alert on src_ip
      - ScopeRegistryGate — look up the src_ip in the authorization manifest
      - RateLimitGate     — flag if src_ip exceeds a request-rate threshold
      - AlwaysTrueGate    — MVP / synthetic testing
    """

    def is_attacker_suspected(self, src_ip: str, target_asset: str) -> bool:
        ...


class AlwaysTrueGate:
    """MVP / synthetic-testing gate. Every src_ip is suspected."""

    def is_attacker_suspected(self, src_ip: str, target_asset: str) -> bool:
        return True


class AlwaysFalseGate:
    """For the allowlist path — authorized red teams pass through."""

    def is_attacker_suspected(self, src_ip: str, target_asset: str) -> bool:
        return False


# ═══════════════════════════════════════════════════════════════════════
# PENDING OUTCOME RECORD
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class PendingOutcome:
    """One unresolved probe waiting for evidence.

    `trap_id` identifies which deception was served — so when evidence
    arrives, the resolver knows which trap to credit. `ttl_sec` bounds
    how long the entry survives without evidence.
    """
    probe_id: str
    src_ip: str
    timestamp: float
    trap_id: Optional[str] = None
    ttl_sec: float = 300.0
    # Free-form extras the resolver may need (e.g., the honeytoken id
    # served in this probe, the decoy service name).
    extras: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.time()
        return (now - self.timestamp) > self.ttl_sec


# ═══════════════════════════════════════════════════════════════════════
# PENDING OUTCOME QUEUE
# ═══════════════════════════════════════════════════════════════════════

class PendingOutcomeQueue:
    """Delayed outcome queue for DANG.

    Two indexes are kept:
      - by_probe_id : probe_id -> PendingOutcome   (direct lookup)
      - by_src_ip   : src_ip   -> list[probe_id]   (evidence matching)

    The queue is bounded by `max_entries` per src_ip and `max_total`.
    Entries older than `default_ttl_sec` auto-resolve with None and are
    purged on any operation that calls `_cleanup_expired()`.

    Resolution:
      - `resolve_outcome(probe_id, score)` — explicit resolution when
        evidence arrives. `score=None` means ambiguous (silent).
      - `resolve_by_src_ip(src_ip, score_fn)` — iterate pending probes
        for a src_ip and let the caller score each one. The evidence-
        matching rules live in `score_fn` (wired later).
      - `purge_expired()` — auto-resolve expired entries with None.
    """

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        default_ttl_sec: float = 300.0,
        max_entries_per_src_ip: int = 64,
        max_total: int = 10000,
    ):
        self.logger = logger or logging.getLogger("dang.pending_outcomes")
        self.default_ttl_sec = float(default_ttl_sec)
        self.max_entries_per_src_ip = int(max_entries_per_src_ip)
        self.max_total = int(max_total)

        self._by_probe_id: Dict[str, PendingOutcome] = {}
        self._by_src_ip: Dict[str, List[str]] = defaultdict(list)

        # Resolution callbacks. When a probe resolves, every callback is
        # invoked with (probe_id, score). DANGBridge registers a callback
        # that feeds the score into its AdaptiveParameters.
        self._resolution_callbacks: List[Callable[[str, Optional[float], Optional[PendingOutcome]], None]] = []

    # ── registration ─────────────────────────────────────────────────

    def register_resolution_callback(
        self,
        cb: Callable[[str, Optional[float], Optional[PendingOutcome]], None],
    ) -> None:
        """Register a callback invoked on every resolution.

        Signature: cb(probe_id: str, score: Optional[float],
        record: Optional[PendingOutcome]) -> None.

        The `record` is the PendingOutcome that was resolved (or None
        if the probe_id was not found). It carries `extras` — the
        trap artifacts the scorer matched against — so the callback
        can route per-trap updates (e.g., DeceptionPlanner.observe_outcome).

        DANGBridge._on_outcome_resolved registers here.
        """
        self._resolution_callbacks.append(cb)

    # ── enqueue ──────────────────────────────────────────────────────

    def enqueue(
        self,
        probe_id: str,
        src_ip: str,
        timestamp: Optional[float] = None,
        trap_id: Optional[str] = None,
        ttl_sec: Optional[float] = None,
        extras: Optional[Dict[str, Any]] = None,
    ) -> PendingOutcome:
        """Add a probe to the queue. Returns the stored record.

        If the probe_id is already queued, the existing record is
        returned (idempotent). If either the per-src_ip or total cap is
        exceeded, the oldest entry is evicted (and auto-resolved with
        None if it was still pending).
        """
        if probe_id in self._by_probe_id:
            return self._by_probe_id[probe_id]

        self._cleanup_expired()

        if timestamp is None:
            timestamp = time.time()
        if ttl_sec is None:
            ttl_sec = self.default_ttl_sec

        # Per-src_ip eviction — oldest first
        src_entries = self._by_src_ip[src_ip]
        if len(src_entries) >= self.max_entries_per_src_ip:
            oldest_id = src_entries[0]
            self._resolve_and_remove(oldest_id, score=None)

        # Total eviction — oldest first across all src_ips
        if len(self._by_probe_id) >= self.max_total:
            oldest = min(
                self._by_probe_id.values(),
                key=lambda p: p.timestamp,
            )
            self._resolve_and_remove(oldest.probe_id, score=None)

        record = PendingOutcome(
            probe_id=probe_id,
            src_ip=src_ip,
            timestamp=float(timestamp),
            trap_id=trap_id,
            ttl_sec=float(ttl_sec),
            extras=dict(extras or {}),
        )
        self._by_probe_id[probe_id] = record
        self._by_src_ip[src_ip].append(probe_id)
        return record

    # ── resolution ───────────────────────────────────────────────────

    def resolve_outcome(
        self,
        probe_id: str,
        score: Optional[float],
    ) -> bool:
        """Explicitly resolve a pending probe.

        score=None means ambiguous (silent). Returns True if the probe
        was found and resolved, False if it was already resolved or
        never queued.
        """
        if probe_id not in self._by_probe_id:
            self.logger.debug("resolve_outcome: unknown probe_id", probe_id=probe_id)
            return False
        self._resolve_and_remove(probe_id, score)
        return True

    def resolve_by_src_ip(
        self,
        src_ip: str,
        score_fn: Callable[[PendingOutcome], Optional[float]],
    ) -> int:
        """Resolve every pending probe from `src_ip` using `score_fn`.

        `score_fn(record)` returns the score for that probe, or None to
        leave it pending. The evidence-matching rules live in score_fn —
        this method just iterates and dispatches.

        Returns the number of probes resolved.
        """
        pending_ids = list(self._by_src_ip.get(src_ip, []))
        resolved = 0
        for probe_id in pending_ids:
            record = self._by_probe_id.get(probe_id)
            if record is None:
                continue
            try:
                score = score_fn(record)
            except Exception as e:
                self.logger.warning(
                    "score_fn failed", probe_id=probe_id, error=str(e),
                )
                continue
            if score is None:
                # Not yet evidence — leave pending
                continue
            self._resolve_and_remove(probe_id, score)
            resolved += 1
        return resolved

    # ── TTL cleanup ──────────────────────────────────────────────────

    def purge_expired(self) -> int:
        """Auto-resolve expired entries with None. Returns count purged."""
        return self._cleanup_expired()

    def _cleanup_expired(self) -> int:
        now = time.time()
        expired_ids = [
            pid for pid, rec in self._by_probe_id.items()
            if rec.is_expired(now)
        ]
        for pid in expired_ids:
            self._resolve_and_remove(pid, score=None)
        if expired_ids:
            self.logger.debug("Pending queue expired", count=len(expired_ids))
        return len(expired_ids)

    # ── internal ─────────────────────────────────────────────────────

    def _resolve_and_remove(self, probe_id: str, score: Optional[float]) -> None:
        record = self._by_probe_id.pop(probe_id, None)
        if record is None:
            return
        # Remove from the per-src_ip list
        src_list = self._by_src_ip.get(record.src_ip)
        if src_list is not None:
            try:
                src_list.remove(probe_id)
            except ValueError:
                pass
            if not src_list:
                del self._by_src_ip[record.src_ip]

        # Fire resolution callbacks
        for cb in self._resolution_callbacks:
            try:
                cb(probe_id, score, record)
            except Exception as e:
                self.logger.warning(
                    "resolution callback failed",
                    probe_id=probe_id, error=str(e),
                )

    # ── inspection ───────────────────────────────────────────────────

    def pending_count(self) -> int:
        return len(self._by_probe_id)

    def pending_for_src_ip(self, src_ip: str) -> List[PendingOutcome]:
        ids = self._by_src_ip.get(src_ip, [])
        return [self._by_probe_id[pid] for pid in ids if pid in self._by_probe_id]

    def stats(self) -> Dict[str, Any]:
        return {
            "pending_total": len(self._by_probe_id),
            "src_ips_tracked": len(self._by_src_ip),
            "max_total": self.max_total,
            "max_per_src_ip": self.max_entries_per_src_ip,
            "default_ttl_sec": self.default_ttl_sec,
        }
