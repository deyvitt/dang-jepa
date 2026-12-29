# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
synthetic_generator.py — Generate realistic ARTEX-style attacker probes.

This module creates synthetic AttackerProbe objects that mimic the
behavioral patterns of ARTEX-level AOFs. These are used for:
1. Testing ingest_threat_intel() without needing real external feeds
2. Pre-calibrating DANGBridge before real traffic arrives
3. Stress-testing the defensive perimeter

The generator produces multi-stage probe sequences that simulate:
- Reconnaissance (low-entropy, high-volume)
- Exploitation attempts (high-entropy, targeted)
- Swarm behavior (concurrent, repetitive)
- Multi-stage attacks (recon → exploit → exfil)
"""
from __future__ import annotations
import hashlib
import time
from typing import Any, Dict, List, Optional
import numpy as np

from .feed_protocol import ThreatSignature


class SyntheticARTEXGenerator:
    """Generate realistic ARTEX-style attacker probe sequences.

    Usage:
        gen = SyntheticARTEXGenerator(seed=42)

        # Single probe
        probe_dict = gen.generate_reconnaissance_probe()

        # Full threat signature (for ingest_threat_intel)
        sig = gen.generate_threat_signature(attack_type="exploitation", severity="high")

        # Multi-stage attack sequence
        sequence = gen.generate_multistage_attack(stages=["recon", "exploit", "exfil"])
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self._counter = 0

    def _next_probe_id(self, prefix: str) -> str:
        self._counter += 1
        return f"synth_{prefix}_{self._counter}_{int(time.time())}"

    # ── Single-stage probes ───────────────────────────────────────

    def generate_reconnaissance_probe(self, src_ip: str = "10.0.0.1") -> Dict[str, Any]:
        """Low-entropy, high-volume reconnaissance probe.

        Simulates an attacker scanning for vulnerabilities.
        """
        probe_id = self._next_probe_id("recon")
        features = {
            "request_type": "scan",
            "target_port": int(self.rng.choice([22, 80, 443, 8080, 3306, 5432])),
            "user_agent": "Mozilla/5.0 (compatible; Scanner/1.0)",
            "payload_size": int(self.rng.integers(100, 500)),
            "concurrency": int(self.rng.integers(10, 50)),
            "entropy": float(self.rng.uniform(0.1, 0.4)),  # low entropy
        }
        return {
            "probe_id": probe_id,
            "timestamp": time.time(),
            "src_ip": src_ip,
            "target_asset": "api.example.com",
            "features": features,
            "synapse_keys": [("recon", "port_scan")],
            "user_id": "attacker",
            "session_id": f"session_{probe_id}",
        }

    def generate_exploitation_probe(self, src_ip: str = "10.0.0.2") -> Dict[str, Any]:
        """High-entropy, targeted exploitation probe.

        Simulates an attacker attempting a specific exploit.
        """
        probe_id = self._next_probe_id("exploit")
        payload_hash = hashlib.sha256(f"exploit_{self._counter}".encode()).hexdigest()[:16]
        exploit_type = str(self.rng.choice(["sql_injection", "xss", "rce", "ssrf", "path_traversal"]))
        features = {
            "request_type": "exploit",
            "target_endpoint": "/api/v1/auth",
            "payload_hash": payload_hash,
            "payload_size": int(self.rng.integers(1000, 5000)),
            "concurrency": 1,
            "exploit_type": exploit_type,
            "entropy": float(self.rng.uniform(0.7, 0.95)),  # high entropy
        }
        return {
            "probe_id": probe_id,
            "timestamp": time.time(),
            "src_ip": src_ip,
            "target_asset": "api.example.com",
            "features": features,
            "synapse_keys": [("exploit", exploit_type)],
            "user_id": "attacker",
            "session_id": f"session_{probe_id}",
        }

    def generate_swarm_probe(self, src_ip: str = "10.0.0.3") -> Dict[str, Any]:
        """Swarm-style probe (concurrent, repetitive).

        Simulates an AOF swarm attacking in parallel.
        """
        probe_id = self._next_probe_id("swarm")
        features = {
            "request_type": "swarm",
            "target_endpoint": "/api/v1/data",
            "payload_size": int(self.rng.integers(200, 800)),
            "concurrency": int(self.rng.integers(100, 500)),
            "pattern_repetition": int(self.rng.integers(50, 200)),
            "entropy": float(self.rng.uniform(0.2, 0.5)),
        }
        return {
            "probe_id": probe_id,
            "timestamp": time.time(),
            "src_ip": src_ip,
            "target_asset": "api.example.com",
            "features": features,
            "synapse_keys": [("swarm", "ddos_like")],
            "user_id": "attacker",
            "session_id": f"session_{probe_id}",
        }

    def generate_exfiltration_probe(self, src_ip: str = "10.0.0.4") -> Dict[str, Any]:
        """Data exfiltration attempt (post-exploitation).

        Simulates an attacker trying to extract data after a successful exploit.
        """
        probe_id = self._next_probe_id("exfil")
        features = {
            "request_type": "exfil",
            "target_endpoint": "/api/v1/export",
            "payload_size": int(self.rng.integers(5000, 50000)),
            "concurrency": int(self.rng.integers(1, 5)),
            "encoding": str(self.rng.choice(["base64", "gzip", "chunked"])),
            "entropy": float(self.rng.uniform(0.8, 0.99)),  # very high entropy
        }
        return {
            "probe_id": probe_id,
            "timestamp": time.time(),
            "src_ip": src_ip,
            "target_asset": "api.example.com",
            "features": features,
            "synapse_keys": [("exfil", "data_theft")],
            "user_id": "attacker",
            "session_id": f"session_{probe_id}",
        }

    # ── Multi-stage attack sequences ──────────────────────────────

    def generate_multistage_attack(
        self,
        stages: Optional[List[str]] = None,
        src_ip: str = "10.0.0.5",
    ) -> List[Dict[str, Any]]:
        """Generate a multi-stage attack sequence.

        Args:
            stages: List of stage names. Default: ["recon", "exploit", "exfil"]
            src_ip: Source IP for all probes in the sequence

        Returns:
            List of probe dicts, one per stage, with increasing timestamps.
        """
        if stages is None:
            stages = ["recon", "exploit", "exfil"]

        generators = {
            "recon": self.generate_reconnaissance_probe,
            "exploit": self.generate_exploitation_probe,
            "swarm": self.generate_swarm_probe,
            "exfil": self.generate_exfiltration_probe,
        }

        probes = []
        base_time = time.time()
        for i, stage in enumerate(stages):
            gen_fn = generators.get(stage)
            if gen_fn is None:
                raise ValueError(f"Unknown stage: {stage}. Valid: {list(generators.keys())}")
            probe = gen_fn(src_ip=src_ip)
            # Stagger timestamps to simulate real attack progression
            probe["timestamp"] = base_time + (i * 60)  # 1 minute between stages
            # Share session_id across stages to link them
            probe["session_id"] = f"multistage_{base_time}"
            probes.append(probe)

        return probes

    # ── Threat signatures (for ingest_threat_intel) ───────────────

    def generate_threat_signature(
        self,
        attack_type: str = "reconnaissance",
        severity: str = "medium",
    ) -> Dict[str, Any]:
        """Generate a ThreatSignature for ingest_threat_intel().

        Args:
            attack_type: "reconnaissance", "exploitation", "swarm", or "exfiltration"
            severity: "low", "medium", "high", "critical"

        Returns:
            Dict matching ThreatSignature format, ready for ingest_threat_intel().
        """
        type_to_generator = {
            "reconnaissance": self.generate_reconnaissance_probe,
            "exploitation": self.generate_exploitation_probe,
            "swarm": self.generate_swarm_probe,
            "exfiltration": self.generate_exfiltration_probe,
        }

        type_to_trap = {
            "reconnaissance": "tarpit",
            "exploitation": "honeytoken",
            "swarm": "decoy_service",
            "exfiltration": "cycle_induction",
        }

        type_to_adjustment = {
            "reconnaissance": 0.9,
            "exploitation": 0.7,
            "swarm": 0.6,
            "exfiltration": 0.5,
        }

        gen_fn = type_to_generator.get(attack_type)
        if gen_fn is None:
            raise ValueError(f"Unknown attack_type: {attack_type}. Valid: {list(type_to_generator.keys())}")

        synthetic_probe = gen_fn()

        return {
            "name": f"synthetic_{attack_type}_attack",
            "severity": severity,
            "source": "synthetic_generator",
            "timestamp": time.time(),
            "synthetic_probe": synthetic_probe,
            "recommended_trap": type_to_trap[attack_type],
            "energy_threshold_adjustment": type_to_adjustment[attack_type],
            "metadata": {
                "attack_type": attack_type,
                "generator_version": "1.0",
                "probe_id": synthetic_probe["probe_id"],
            },
        }

    def generate_threat_signature_object(
        self,
        attack_type: str = "reconnaissance",
        severity: str = "medium",
    ) -> ThreatSignature:
        """Generate a ThreatSignature dataclass object.

        Same as generate_threat_signature() but returns a ThreatSignature
        instead of a dict.
        """
        sig_dict = self.generate_threat_signature(attack_type, severity)
        return ThreatSignature(
            name=sig_dict["name"],
            severity=sig_dict["severity"],
            source=sig_dict["source"],
            timestamp=sig_dict["timestamp"],
            synthetic_probe=sig_dict["synthetic_probe"],
            recommended_trap=sig_dict["recommended_trap"],
            energy_threshold_adjustment=sig_dict["energy_threshold_adjustment"],
            metadata=sig_dict["metadata"],
        )
