# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
threat_intel — Passive reconnaissance tier for ARTEX-level AOF defense.

This sub-project runs as a background process, entirely decoupled from
the real-time ingest_probe loop. It:
1. Monitors external sources (GitHub, threat intel feeds, forums)
2. Translates raw intel into AttackerProbe-compatible signatures
3. Calls DANGBridge.ingest_threat_intel() to pre-harden the perimeter

The drones don't fight; they just fly the perimeter, spot the dust
clouds of an approaching army, and radio back to the castle to raise
the drawbridge before the army arrives.
"""
from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature
from .synthetic_generator import SyntheticARTEXGenerator

__all__ = [
    "ThreatIntelFeedProtocol",
    "ThreatSignature",
    "SyntheticARTEXGenerator",
]
