# src/threat_intel/honeypot_monitor.py

# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
honey_monitor.py - Watches A local log file (e.g., ./honeypot_access.log 
or Nginx/Apache logs). It catches Actual, live attacks hitting your own 
infrastructure right now. This is the ultimate ground-truth data. Instead 
of relying on synthetic data, this drone parses real attacker behavior 
(IP, target, user-agent, status code) and feeds it directly into 
dang.ingest_probe(). This gives the BehavioralProbeEncoder real adversary 
TTPs to train on, making the latent space highly attuned to actual threats.
"""
from __future__ import annotations
import logging
import os
import time
import re
from typing import List

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("honeypot_monitor")

LOG_REGEX = re.compile(
    r'(?P<ip>\d+\.\d+\.\d+\.\d+)\s+\S+\s+\S+\s+\[(?P<timestamp>[^\]]+)\]\s+'
    r'"(?P<method>\w+)\s+(?P<target>[^\s]+)\s+[^"]+"\s+(?P<status>\d+)\s+\d+\s+"[^"]*"\s+"(?P<user_agent>[^"]*)"'
)


class LocalHoneypotMonitor(ThreatIntelFeedProtocol):
    """Watches a local log file for new attack attempts."""

    def __init__(
        self,
        log_file_path: str = "./honeypot_access.log",
        poll_interval_seconds: int = 10,
        bridge=None,
    ):
        self.log_file_path = log_file_path
        self.poll_interval = int(poll_interval_seconds)
        self._last_poll_time = 0.0
        self._last_byte_offset = 0
        self.bridge = bridge
        logger.info(f"LocalHoneypotMonitor initialized watching: {log_file_path}")

    @property
    def name(self) -> str:
        return "local_honeypot_monitor"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time

        if not os.path.exists(self.log_file_path):
            open(self.log_file_path, 'a').close()
            return []

        new_signatures = []

        try:
            with open(self.log_file_path, 'r') as f:
                f.seek(self._last_byte_offset)
                lines = f.readlines()
                self._last_byte_offset = f.tell()

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                match = LOG_REGEX.search(line)
                if not match:
                    continue

                ip = match.group("ip")
                target = match.group("target")
                status = int(match.group("status"))
                user_agent = match.group("user_agent")

                is_suspicious = status >= 400 or any(
                    bad in user_agent.lower() 
                    for bad in ["sqlmap", "nmap", "nikto", "curl", "python-requests"]
                )

                if is_suspicious:
                    sig = ThreatSignature(
                        name=f"Honeypot Hit: {ip} -> {target}",
                        severity="high" if status >= 500 else "medium",
                        source=self.name,
                        recommended_trap="tarpit",
                        energy_threshold_adjustment=0.8,
                        metadata={
                            "ip": ip,
                            "target": target,
                            "status": status,
                            "user_agent": user_agent,
                        },
                    )
                    new_signatures.append(sig)

        except Exception as e:
            logger.error(f"[{self.name}] Error reading log file: {e}")

        if new_signatures:
            logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new honeypot hits")

        return new_signatures
