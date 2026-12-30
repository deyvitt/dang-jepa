# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
cisa_kev_monitor.py — CISA Known Exploited Vulnerabilities monitor.
Polls CISA's KEV catalog — the highest-signal CVE feed available.
If a vulnerability is in KEV, it is being ACTIVELY EXPLOITED in the
wild right now. This is far more valuable than raw NVD data because
it filters out theoretical vulnerabilities and focuses on what
attackers are actually using.

For ARTEX defense, this is critical: when a new LLM/agent CVE hits KEV,
automated scanners will target it within hours. DANG pre-warms the
DeceptionPlanner to serve decoy_service traps for that CVE immediately.
"""
from __future__ import annotations
import json
import logging
import time
import urllib.request
import urllib.error
from typing import List, Set
from datetime import datetime, timedelta, timezone

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("cisa_kev_monitor")

# CISA KEV JSON feed URL (public, no auth required)
CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

# Keywords that indicate AI/Agent relevance
AI_AGENT_KEYWORDS = [
    "llm", "large language model", "agent", "prompt", "injection",
    "model", "ai", "artificial intelligence", "chatbot", "gpt",
    "claude", "gemini", "langchain", "autogen", "crew", "swarm",
    "artex", "jailbreak",
]


class CisaKevMonitor(ThreatIntelFeedProtocol):
    """Passive monitor for CISA's Known Exploited Vulnerabilities catalog."""

    def __init__(
        self,
        poll_interval_seconds: int = 3600,  # 1 hour (KEV updates daily)
        lookback_days: int = 7,  # Only report CVEs added in last N days
    ):
        self.poll_interval = int(poll_interval_seconds)
        self.lookback_days = int(lookback_days)
        self._last_poll_time = 0.0
        self._seen_cve_ids: Set[str] = set()
        logger.info(f"CisaKevMonitor initialized (lookback={self.lookback_days} days)")

    @property
    def name(self) -> str:
        return "cisa_kev_monitor"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling CISA KEV catalog...")

        new_signatures: List[ThreatSignature] = []

        try:
            req = urllib.request.Request(
                CISA_KEV_URL,
                headers={
                    "User-Agent": "DANG-Threat-Intel/1.0 (Passive Monitor)",
                    "Accept": "application/json",
                },
            )
            logger.info(f"[{self.name}] Sending HTTP request (timeout=15s)...")

            with urllib.request.urlopen(req, timeout=15) as response:
                json_data = response.read().decode('utf-8')
                logger.info(f"[{self.name}] Received {len(json_data)} bytes, status={response.status}")

            data = json.loads(json_data)
            vulnerabilities = data.get("vulnerabilities", [])
            logger.info(f"[{self.name}] Total KEV entries: {len(vulnerabilities)}")

            # Filter to recently added CVEs
            cutoff_date = datetime.now(timezone.utc) - timedelta(days=self.lookback_days)
            recent_vulns = []
            for vuln in vulnerabilities:
                date_added_str = vuln.get("dateAdded", "")
                if not date_added_str:
                    continue
                try:
                    date_added = datetime.strptime(date_added_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    if date_added >= cutoff_date:
                        recent_vulns.append(vuln)
                except ValueError:
                    continue

            logger.info(f"[{self.name}] Recent KEV entries (last {self.lookback_days} days): {len(recent_vulns)}")

            for vuln in recent_vulns:
                cve_id = vuln.get("cveID", "UNKNOWN")
                if cve_id in self._seen_cve_ids:
                    continue
                self._seen_cve_ids.add(cve_id)

                vendor = vuln.get("vendorProject", "Unknown")
                product = vuln.get("product", "Unknown")
                short_desc = vuln.get("shortDescription", "")
                known_ransomware = vuln.get("knownRansomwareCampaignUse", "Unknown")
                date_added = vuln.get("dateAdded", "Unknown")

                # Check if AI/Agent related
                text_to_check = f"{vendor} {product} {short_desc}".lower()
                is_ai_related = any(kw in text_to_check for kw in AI_AGENT_KEYWORDS)

                # All KEV entries are critical by definition (actively exploited)
                # AI-related ones get extra urgency
                if is_ai_related:
                    severity = "critical"
                    recommended_trap = "decoy_service"
                    energy_adjustment = 0.5  # Very tight threshold
                else:
                    severity = "high"
                    recommended_trap = "tarpit"
                    energy_adjustment = 0.7

                sig = ThreatSignature(
                    name=f"CISA KEV: {cve_id} ({vendor} {product})",
                    severity=severity,
                    source=self.name,
                    recommended_trap=recommended_trap,
                    energy_threshold_adjustment=energy_adjustment,
                    metadata={
                        "cve_id": cve_id,
                        "vendor": vendor,
                        "product": product,
                        "description": short_desc[:300],
                        "date_added": date_added,
                        "ransomware_use": known_ransomware,
                        "ai_related": is_ai_related,
                        "type": "cisa_kev",
                    },
                )
                new_signatures.append(sig)

                if is_ai_related:
                    logger.info(f"[{self.name}] 🚨 AI-RELATED KEV: {cve_id} — {vendor} {product}")
                else:
                    logger.info(f"[{self.name}] NEW KEV: {cve_id} — {vendor} {product}")

        except urllib.error.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e.code} {e.reason}")
        except urllib.error.URLError as e:
            logger.error(f"[{self.name}] URL error: {e.reason}")
        except json.JSONDecodeError as e:
            logger.error(f"[{self.name}] JSON parse error: {e}")
        except TimeoutError:
            logger.error(f"[{self.name}] Request timed out after 15s")
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {type(e).__name__}: {e}")

        logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new signatures")
        return new_signatures
