# src/threat_intel/cloud_tracker.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
cloud_tracker.py — Cloud Security Bulletin Tracker.
Polls official cloud provider security feeds (AWS, Azure, GCP) for 
newly disclosed infrastructure vulnerabilities, IAM flaws, and 
service misconfigurations.

WHY THIS MATTERS FOR DANG-JEPA:
ARTEX agents routinely scan for exposed cloud metadata, S3 buckets, 
and IAM credentials. By catching these disclosures early, DANG pre-warms 
specific traps (e.g., honeytokens for fake IAM credentials, decoy 
services for fake S3 bucket listings) to poison the attacker's 
reconnaissance graph.
"""
from __future__ import annotations
import re
import time
import logging
import hashlib
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set
from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("cloud_tracker")

# ═══════════════════════════════════════════════════════════════════════
# RSS FEED URLS (AWS Security Bulletins, etc.)
# ═══════════════════════════════════════════════════════════════════════

CLOUD_RSS_URLS = [
    "https://aws.amazon.com/security/security-bulletins/feed/",
    # Azure and GCP often use Atom or JSON, but AWS RSS is highly reliable
]

# ═══════════════════════════════════════════════════════════════════════
# PRODUCT/KEYWORD → TRAP MAPPING
# ═══════════════════════════════════════════════════════════════════════

PRODUCT_TRAP_MAP: Dict[str, Dict[str, any]] = {
    "iam": {
        "trap": "honeytoken",
        "kind": "fake_iam_cred",
        "description": "IAM / Identity (Fake Credential)",
    },
    "credentials": {
        "trap": "honeytoken",
        "kind": "fake_iam_cred",
        "description": "Cloud Credentials (Fake)",
    },
    "metadata": {
        "trap": "honeytoken",
        "kind": "fake_metadata_token",
        "description": "Instance Metadata Service (Fake Token)",
    },
    "s3": {
        "trap": "decoy_service",
        "description": "S3 / Storage (Fake Bucket Listing)",
    },
    "storage": {
        "trap": "decoy_service",
        "description": "Cloud Storage (Fake Listing)",
    },
    "lambda": {
        "trap": "cycle_induction",
        "description": "Serverless / Lambda (Infinite Loop)",
    },
    "serverless": {
        "trap": "cycle_induction",
        "description": "Serverless (Infinite Loop)",
    },
    "ec2": {
        "trap": "tarpit",
        "delay_ms": 10000,
        "description": "EC2 / Compute (Tarpit)",
    },
    "azure": {
        "trap": "honeytoken",
        "kind": "fake_azure_cred",
        "description": "Azure Services (Fake Credential)",
    },
    "gcp": {
        "trap": "honeytoken",
        "kind": "fake_gcp_cred",
        "description": "Google Cloud Platform (Fake Service Account)",
    },
}


class CloudTracker(ThreatIntelFeedProtocol):
    """Passive monitor for Cloud Provider security bulletins."""

    def __init__(
        self,
        poll_interval_seconds: int = 600,  # 10 minutes
        max_lookback_hours: int = 48,
    ):
        self.poll_interval = int(poll_interval_seconds)
        self.max_lookback_hours = int(max_lookback_hours)
        self._last_poll_time = 0.0
        self._seen_ids: Set[str] = set()
        self._working_rss_url: Optional[str] = None
        logger.info(f"CloudTracker initialized (poll_interval={self.poll_interval}s, lookback={self.max_lookback_hours}h)")

    @property
    def name(self) -> str:
        return "cloud_tracker"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling Cloud security feeds...")

        new_signatures: List[ThreatSignature] = []

        for rss_url in CLOUD_RSS_URLS:
            try:
                signatures = self._poll_rss(rss_url)
                if signatures is not None:
                    self._working_rss_url = rss_url
                    new_signatures.extend(signatures)
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to poll {rss_url}: {e}")
                continue

        if not new_signatures and self._working_rss_url is None:
            logger.error(f"[{self.name}] All Cloud RSS URLs failed")

        logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new signatures")
        return new_signatures

    def _poll_rss(self, rss_url: str) -> Optional[List[ThreatSignature]]:
        try:
            req = urllib.request.Request(
                rss_url,
                headers={
                    "User-Agent": "DANG-Threat-Intel/1.0 (CloudTracker)",
                    "Accept": "application/rss+xml, application/xml, text/xml",
                },
            )
            logger.info(f"[{self.name}] Sending HTTP request to {rss_url} (timeout=15s)...")

            with urllib.request.urlopen(req, timeout=15) as response:
                xml_data = response.read().decode("utf-8")
                logger.info(f"[{self.name}] Received {len(xml_data)} bytes, status={response.status}")

            return self._parse_rss(xml_data)

        except urllib.error.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e.code} {e.reason}")
            return None
        except urllib.error.URLError as e:
            logger.error(f"[{self.name}] URL error: {e.reason}")
            return None
        except ET.ParseError as e:
            logger.error(f"[{self.name}] XML parse error: {e}")
            return None
        except TimeoutError:
            logger.error(f"[{self.name}] Request timed out after 15s")
            return None
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {type(e).__name__}: {e}")
            return None

    def _parse_rss(self, xml_data: str) -> List[ThreatSignature]:
        root = ET.fromstring(xml_data)
        items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
        logger.info(f"[{self.name}] Found {len(items)} items in RSS feed")

        new_signatures: List[ThreatSignature] = []
        cutoff_time = datetime.now(timezone.utc).timestamp() - (self.max_lookback_hours * 3600)

        for item in items:
            try:
                sig = self._parse_item(item, cutoff_time)
                if sig is not None:
                    new_signatures.append(sig)
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to parse item: {e}")
                continue

        return new_signatures

    def _parse_item(self, item: ET.Element, cutoff_time: float) -> Optional[ThreatSignature]:
        title_elem = item.find("title") or item.find("{http://www.w3.org/2005/Atom}title")
        title = title_elem.text.strip() if title_elem is not None and title_elem.text else ""

        desc_elem = item.find("description") or item.find("{http://www.w3.org/2005/Atom}summary") or item.find("{http://www.w3.org/2005/Atom}content")
        description = desc_elem.text.strip() if desc_elem is not None and desc_elem.text else ""

        link_elem = item.find("link") or item.find("{http://www.w3.org/2005/Atom}link")
        link = link_elem.get("href", "") if link_elem is not None and link_elem.get("href") else (link_elem.text.strip() if link_elem is not None and link_elem.text else "")

        pub_date_elem = item.find("pubDate") or item.find("{http://www.w3.org/2005/Atom}published") or item.find("{http://www.w3.org/2005/Atom}updated")
        pub_date_str = pub_date_elem.text.strip() if pub_date_elem is not None and pub_date_elem.text else ""
        pub_timestamp = self._parse_rss_date(pub_date_str)

        if pub_timestamp and pub_timestamp < cutoff_time:
            return None

        cve_id = self._extract_cve_id(title + " " + description)
        # Use title + description to ensure we never hash an empty string
        text_to_hash = (title + " " + description).strip()
        item_id = cve_id if cve_id else f"CLD-{hashlib.md5(text_to_hash.encode()).hexdigest()[:8]}"

        if item_id in self._seen_ids:
            return None
        self._seen_ids.add(item_id)

        severity = "medium"
        if "critical" in title.lower() or "critical" in description.lower():
            severity = "critical"
        elif "high" in title.lower() or "high" in description.lower():
            severity = "high"

        trap_info = self._map_product_to_trap(title + " " + description)
        recommended_trap = trap_info["trap"]
        energy_adjustment = 0.7 if severity in ("critical", "high") else 0.9

        sig = ThreatSignature(
            name=f"Cloud Vulnerability: {item_id} — {trap_info['description']}",
            severity=severity,
            source=self.name,
            recommended_trap=recommended_trap,
            energy_threshold_adjustment=energy_adjustment,
            metadata={
                "item_id": item_id,
                "cve_id": cve_id,
                "title": title,
                "description": description[:300],
                "link": link,
                "pub_date": pub_date_str,
                "product": trap_info["description"],
                "trap_details": trap_info,
                "type": "cloud_vulnerability",
            },
        )

        logger.info(
            f"[{self.name}] 🚨 NEW: {item_id} — {trap_info['description']} "
            f"(severity={severity}, trap={recommended_trap})"
        )

        return sig

    def _extract_cve_id(self, text: str) -> Optional[str]:
        match = re.search(r"CVE-\d{4}-\d{4,}", text, re.IGNORECASE)
        return match.group(0).upper() if match else None

    def _parse_rss_date(self, date_str: str) -> Optional[float]:
        if not date_str:
            return None
        formats = [
            "%a, %d %b %Y %H:%M:%S %z",
            "%a, %d %b %Y %H:%M:%S %Z",
            "%Y-%m-%dT%H:%M:%S%z",
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                continue
        return None

    def _map_product_to_trap(self, text: str) -> Dict[str, any]:
        text_lower = text.lower()
        for product_keyword, trap_info in PRODUCT_TRAP_MAP.items():
            if product_keyword in text_lower:
                return trap_info
        
        # Default fallback for generic cloud issues
        return {
            "trap": "honeytoken",
            "kind": "fake_generic_cloud_cred",
            "description": "Cloud Generic (Fake Credential)",
        }
