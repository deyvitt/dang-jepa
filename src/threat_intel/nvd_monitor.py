# src/threat_intel/nvd_monitor.py

# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
nvd_monitor.py - Watches the National Vulnerability Database (NVD) official
JSON feed. It catches newly published, official scored vulnerabilities (CVEs)
containing keywords like "LLM", "Agent", "Prompt INjection", or "RCE". The 
moment a new LLM vulnerability is published, automated scanners will target
it within hours. This drone catches it instantly and pre-warms the 
DeceptionPlanner to serve decoy_service traps for that specific CVE before 
the first scanner even hits your perimeter.
"""
from __future__ import annotations
import json
import logging
import os
import time
import urllib.request
import urllib.error
from typing import List
from datetime import datetime, timedelta, timezone

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("nvd_monitor")


class NVDCVEFeedMonitor(ThreatIntelFeedProtocol):
    """Passive monitor for NVD CVEs matching AI/Agent keywords."""

    def __init__(
        self,
        keywords: List[str] = None,
        poll_interval_seconds: int = 300,
    ):
        self.keywords = keywords or ["LLM", "agent", "prompt injection", "RCE", "model"]
        self.poll_interval = int(poll_interval_seconds)
        self._last_poll_time = 0.0
        self._seen_cve_ids = set()
        self._nvd_api_key = os.environ.get("NVD_API_KEY", "")
        logger.info(f"NVDCVEFeedMonitor initialized (API key present: {bool(self._nvd_api_key)})")

    @property
    def name(self) -> str:
        return "nvd_cve_monitor"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling NVD API...")

        new_signatures = []

        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=1)
        start_str = start_date.strftime("%Y-%m-%dT%H:%M:%S.000")
        end_str = end_date.strftime("%Y-%m-%dT%H:%M:%S.000")

        keyword_query = " OR ".join(self.keywords)

        url = (
            f"https://services.nvd.nist.gov/rest/json/cves/2.0?"
            f"pubStartDate={start_str}&pubEndDate={end_str}&keywordSearch={keyword_query.replace(' ', '%20')}"
        )

        try:
            headers = {
                "User-Agent": "DANG-Threat-Intel/1.0",
                "Accept": "application/json",
            }
            if self._nvd_api_key:
                headers["apiKey"] = self._nvd_api_key

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode('utf-8'))

            vulnerabilities = data.get("vulnerabilities", [])
            logger.info(f"[{self.name}] Found {len(vulnerabilities)} matching CVEs in last 24h")

            for vuln in vulnerabilities:
                cve_id = vuln.get("cve", {}).get("id", "UNKNOWN")
                if cve_id in self._seen_cve_ids:
                    continue
                self._seen_cve_ids.add(cve_id)

                descriptions = vuln.get("cve", {}).get("descriptions", [])
                desc = descriptions[0].get("value", "No description") if descriptions else "No description"

                metrics = vuln.get("cve", {}).get("metrics", {})
                cvss_score = 0.0
                for key in ["cvssMetricV31", "cvssMetricV30", "cvssMetricV2"]:
                    if key in metrics:
                        cvss_score = metrics[key][0].get("cvssData", {}).get("baseScore", 0.0)
                        break

                severity = "medium"
                if cvss_score >= 9.0:
                    severity = "critical"
                elif cvss_score >= 7.0:
                    severity = "high"

                sig = ThreatSignature(
                    name=f"NVD CVE: {cve_id}",
                    severity=severity,
                    source=self.name,
                    recommended_trap="decoy_service",
                    energy_threshold_adjustment=0.7 if severity in ("high", "critical") else 0.9,
                    metadata={
                        "cve_id": cve_id,
                        "cvss_score": cvss_score,
                        "description": desc[:200],
                    },
                )
                new_signatures.append(sig)
                logger.info(f"[{self.name}] NEW: {cve_id} (CVSS: {cvss_score}, Severity: {severity})")

        except urllib.error.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e.code} {e.reason}")
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {type(e).__name__}: {e}")

        logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new signatures")
        return new_signatures
