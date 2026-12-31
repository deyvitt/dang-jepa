# src/threat_intel/ms_tracker.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
ms_tracker.py — Microsoft Security Response Center (MSRC) monitor.
Polls MSRC RSS feed for newly published vulnerabilities affecting
Microsoft products (Windows, Exchange, Active Directory, Azure,
SharePoint, SQL Server, .NET, etc.).

WHY THIS MATTERS FOR DANG-JEPA:
When Microsoft publishes a patch, ARTEX-level AOFs can generate working
exploits within 1 hour using LLMs. DANG needs to pre-warm decoys BEFORE
the first automated scan hits. This drone catches the CVE the moment
Microsoft publishes it, and pre-warms the DeceptionPlanner with the
appropriate trap type based on the affected product.

PRODUCT → TRAP MAPPING:
- Exchange Server → decoy_service (fake OWA/ECP login)
- Active Directory → fake_service_banner (fake LDAP/Kerberos)
- SharePoint → playwright_honeypot (fake admin portal)
- SQL Server → fake_service_banner (fake SQL banner on port 14330)
- .NET / ASP.NET → honeytoken (fake JWT/API key)
- Azure → honeytoken (fake Azure IAM credential)
- Windows RDP → tarpit (slow down RDP brute force)
"""
from __future__ import annotations
import logging
import time
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Set, Tuple, Any
from datetime import datetime, timezone

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("ms_tracker")

# ═══════════════════════════════════════════════════════════════════════
# MSRC RSS FEED URLS (with fallbacks)
# ═══════════════════════════════════════════════════════════════════════

MSRC_RSS_URLS = [
    "https://api.msrc.microsoft.com/update-guide/rss",
]

# ═══════════════════════════════════════════════════════════════════════
# PRODUCT → TRAP MAPPING (Complete & Detailed)
# ═══════════════════════════════════════════════════════════════════════

PRODUCT_TRAP_MAP: Dict[str, Dict[str, Any]] = {
    # ── High-Value Enterprise Targets ─────────────────────────────────
    "exchange": {
        "trap": "decoy_service",
        "endpoints": ["/owa/auth", "/ecp/", "/Microsoft-Server-ActiveSync"],
        "description": "Exchange Server (OWA/ECP)",
    },
    "active directory": {
        "trap": "fake_service_banner",
        "ports": [389, 636, 88],
        "description": "Active Directory (LDAP/Kerberos)",
    },
    "azure ad": {
        "trap": "honeytoken",
        "kind": "fake_azure_cred",
        "description": "Azure Active Directory",
    },
    "sharepoint": {
        "trap": "playwright_honeypot",
        "endpoints": ["/sites/", "/_layouts/", "/_vti_bin/"],
        "description": "SharePoint Server",
    },
    "sql server": {
        "trap": "fake_service_banner",
        "ports": [1433, 1434],
        "description": "SQL Server",
    },
    
    # ── Cloud & Identity ──────────────────────────────────────────────
    "azure": {
        "trap": "honeytoken",
        "kind": "fake_azure_cred",
        "description": "Azure Services",
    },
    "teams": {
        "trap": "honeytoken",
        "kind": "fake_teams_token",
        "description": "Microsoft Teams",
    },
    "office": {
        "trap": "honeytoken",
        "kind": "fake_office_macro",
        "description": "Microsoft Office",
    },

    # ── Web & Network Services ────────────────────────────────────────
    "internet information services": {
        "trap": "decoy_service",
        "endpoints": ["/"],
        "description": "Internet Information Services (IIS)",
    },
    "iis": {
        "trap": "decoy_service",
        "endpoints": ["/"],
        "description": "Internet Information Services (IIS)",
    },
    "remote desktop": {
        "trap": "tarpit",
        "delay_ms": 15000,  # 15-second delay specifically for RDP brute force
        "description": "Remote Desktop Protocol (RDP)",
    },
    "rdp": {
        "trap": "tarpit",
        "delay_ms": 15000,
        "description": "Remote Desktop Protocol (RDP)",
    },
    "upnp": {
        "trap": "decoy_service",
        "description": "Universal Plug and Play (UPnP)",
    },

    # ── Client, Browser & OS ──────────────────────────────────────────
    "edge": {
        "trap": "playwright_honeypot",
        "description": "Microsoft Edge",
    },
    "windows": {
        "trap": "tarpit",
        "delay_ms": 5000,
        "description": "Windows OS",
    },
    ".net": {
        "trap": "honeytoken",
        "kind": "fake_jwt",
        "description": ".NET Framework / .NET Core",
    },
    "asp.net": {
        "trap": "honeytoken",
        "kind": "fake_jwt",
        "description": "ASP.NET",
    },
    
    # ── Vulnerability Type Fallbacks (if product name is vague) ───────
    "spoofing": {
        "trap": "cycle_induction",
        "description": "Spoofing Vulnerability (Cycle Induction)",
    },
    "information disclosure": {
        "trap": "honeytoken",
        "kind": "fake_canary",
        "description": "Information Disclosure (Honeytoken Canary)",
    },
}


# Severity mapping (MSRC uses "Critical", "Important", "Moderate", "Low")
SEVERITY_MAP = {
    "critical": "critical",
    "important": "high",
    "moderate": "medium",
    "low": "low",
}


# ═══════════════════════════════════════════════════════════════════════
# MSTracker DRONE
# ═══════════════════════════════════════════════════════════════════════

class MSTracker(ThreatIntelFeedProtocol):
    """Passive monitor for Microsoft Security Response Center (MSRC) vulnerabilities."""

    def __init__(
        self,
        poll_interval_seconds: int = 300,  # 5 minutes (MSRC updates are time-sensitive)
        max_lookback_hours: int = 24,  # Only process CVEs from last 24 hours
    ):
        self.poll_interval = int(poll_interval_seconds)
        self.max_lookback_hours = int(max_lookback_hours)
        self._last_poll_time = 0.0
        self._seen_cve_ids: Set[str] = set()
        self._working_rss_url: Optional[str] = None
        logger.info(f"MSTracker initialized (poll_interval={self.poll_interval}s, lookback={self.max_lookback_hours}h)")

    @property
    def name(self) -> str:
        return "ms_tracker"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling MSRC RSS feed...")

        new_signatures: List[ThreatSignature] = []

        # Try each RSS URL until one works
        for rss_url in MSRC_RSS_URLS:
            try:
                signatures = self._poll_rss(rss_url)
                if signatures is not None:
                    self._working_rss_url = rss_url
                    new_signatures = signatures
                    break
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to poll {rss_url}: {e}")
                continue

        if not new_signatures and self._working_rss_url is None:
            logger.error(f"[{self.name}] All MSRC RSS URLs failed")

        logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new signatures")
        return new_signatures

    def _poll_rss(self, rss_url: str) -> Optional[List[ThreatSignature]]:
        """Poll a single RSS feed URL. Returns None on failure, empty list on success with no new items."""
        try:
            req = urllib.request.Request(
                rss_url,
                headers={
                    "User-Agent": "DANG-Threat-Intel/1.0 (MSTracker)",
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
        """Parse MSRC RSS XML and extract vulnerability signatures."""
        root = ET.fromstring(xml_data)
        
        # RSS 2.0 format: <rss><channel><item>...</item></channel></rss>
        items = root.findall(".//item")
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
        """Parse a single RSS <item> element into a ThreatSignature."""
        # Extract title (usually contains CVE ID)
        title_elem = item.find("title")
        title = title_elem.text.strip() if title_elem is not None and title_elem.text else ""

        # Extract CVE ID from title (format: "CVE-2026-XXXXX" or similar)
        cve_id = self._extract_cve_id(title)
        if not cve_id:
            logger.debug(f"[{self.name}] Skipping item without CVE ID: {title[:50]}")
            return None

        # Deduplicate
        if cve_id in self._seen_cve_ids:
            return None
        self._seen_cve_ids.add(cve_id)

        # Extract publication date
        pub_date_elem = item.find("pubDate")
        pub_date_str = pub_date_elem.text.strip() if pub_date_elem is not None and pub_date_elem.text else ""
        pub_timestamp = self._parse_rss_date(pub_date_str)
        
        # Skip if older than cutoff
        if pub_timestamp and pub_timestamp < cutoff_time:
            logger.debug(f"[{self.name}] Skipping old CVE {cve_id} (published {pub_date_str})")
            return None

        # Extract description
        desc_elem = item.find("description")
        description = desc_elem.text.strip() if desc_elem is not None and desc_elem.text else ""

        # Extract link
        link_elem = item.find("link")
        link = link_elem.text.strip() if link_elem is not None and link_elem.text else ""

        # Extract severity from categories
        severity = "medium"
        for category in item.findall("category"):
            cat_text = category.text.strip().lower() if category.text else ""
            if cat_text in SEVERITY_MAP:
                severity = SEVERITY_MAP[cat_text]
                break

        # If no severity found, infer from title/description
        if severity == "medium":
            if "critical" in title.lower() or "critical" in description.lower():
                severity = "critical"
            elif "important" in title.lower() or "important" in description.lower():
                severity = "high"

        # Map product to trap type
        trap_info = self._map_product_to_trap(title + " " + description)
        recommended_trap = trap_info["trap"]
        energy_adjustment = 0.7 if severity in ("critical", "high") else 0.9

        sig = ThreatSignature(
            name=f"MSRC CVE: {cve_id} — {trap_info['description']}",
            severity=severity,
            source=self.name,
            recommended_trap=recommended_trap,
            energy_threshold_adjustment=energy_adjustment,
            metadata={
                "cve_id": cve_id,
                "title": title,
                "description": description[:300],
                "link": link,
                "pub_date": pub_date_str,
                "product": trap_info["description"],
                "trap_details": trap_info,
                "type": "msrc_cve",
            },
        )

        logger.info(
            f"[{self.name}] 🚨 NEW: {cve_id} — {trap_info['description']} "
            f"(severity={severity}, trap={recommended_trap})"
        )

        return sig

    def _extract_cve_id(self, text: str) -> Optional[str]:
        """Extract CVE ID from text (format: CVE-YYYY-NNNNN)."""
        import re
        match = re.search(r"CVE-\d{4}-\d{4,}", text, re.IGNORECASE)
        return match.group(0).upper() if match else None

    def _parse_rss_date(self, date_str: str) -> Optional[float]:
        """Parse RSS date format (e.g., 'Tue, 31 Dec 2026 12:00:00 GMT') to timestamp."""
        if not date_str:
            return None
        
        # Common RSS date formats
        formats = [
            "%a, %d %b %Y %H:%M:%S %Z",
            "%a, %d %b %Y %H:%M:%S %z",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%d %H:%M:%S",
        ]
        
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                continue
        
        logger.warning(f"[{self.name}] Could not parse date: {date_str}")
        return None

    def _map_product_to_trap(self, text: str) -> Dict[str, any]:
        """Map product name to recommended trap type based on PRODUCT_TRAP_MAP."""
        text_lower = text.lower()
        
        # Check each product keyword
        for product_keyword, trap_info in PRODUCT_TRAP_MAP.items():
            if product_keyword in text_lower:
                return trap_info
        
        # Default fallback: generic tarpit
        return {
            "trap": "tarpit",
            "delay_ms": 5000,
            "description": "Unknown Microsoft Product",
        }
