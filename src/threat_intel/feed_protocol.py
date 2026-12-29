# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
feed_protocol.py — Interface for threat intel "drones".

Each drone implements ThreatIntelFeedProtocol and polls a specific
external source (GitHub RSS, AlienVault OTX, etc.). The drone translates
raw data into ThreatSignature objects, which are then passed to
DANGBridge.ingest_threat_intel().

The protocol is intentionally minimal: just poll() and name. The drone
is responsible for its own scheduling, error handling, and rate limiting.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@dataclass
class ThreatSignature:
    """Standardized threat signature format.

    This is what the drones produce and what DANGBridge.ingest_threat_intel()
    consumes. All fields except `name` are optional — drones can be as
    specific or as general as their data source allows.
    """
    name: str                                    # Human-readable threat name
    severity: str = "medium"                     # "low", "medium", "high", "critical"
    source: str = ""                             # Where this came from
    timestamp: float = field(default_factory=time.time)

    # Optional: synthetic probe to simulate the attack pattern
    synthetic_probe: Optional[Dict[str, Any]] = None

    # Optional: recommended trap type (e.g., "honeytoken", "tarpit")
    recommended_trap: Optional[str] = None

    # Optional: energy threshold adjustment multiplier (e.g., 0.8 = tighten by 20%)
    energy_threshold_adjustment: Optional[float] = None

    # Optional: additional metadata for downstream consumers
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for DANGBridge.ingest_threat_intel()."""
        return {
            "name": self.name,
            "severity": self.severity,
            "source": self.source,
            "timestamp": self.timestamp,
            "synthetic_probe": self.synthetic_probe,
            "recommended_trap": self.recommended_trap,
            "energy_threshold_adjustment": self.energy_threshold_adjustment,
            "metadata": self.metadata,
        }


@runtime_checkable
class ThreatIntelFeedProtocol(Protocol):
    """Interface for threat intel "drones".

    Each drone polls a specific external source and returns a list of
    ThreatSignature objects. The drone is responsible for:
    - Scheduling (how often to poll)
    - Error handling (network failures, rate limits)
    - Deduplication (don't return the same threat twice)

    The DANGBridge calls poll() periodically (e.g., every 5 minutes) and
    passes each ThreatSignature to ingest_threat_intel().

    Example implementation:
        class GitHubARTEXMonitor:
            @property
            def name(self) -> str:
                return "github_arTEX_monitor"

            def poll(self) -> List[ThreatSignature]:
                # Fetch RSS feed, parse, dedupe, return new signatures
                ...
    """

    @property
    def name(self) -> str:
        """Human-readable name for this feed."""
        ...

    def poll(self) -> List[ThreatSignature]:
        """Poll the external source and return new threat signatures.

        Returns an empty list if no new threats are found.
        The drone should track what it has already returned to avoid duplicates.
        """
        ...
