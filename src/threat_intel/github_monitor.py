# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
github_monitor.py — Passive GitHub RSS monitor for AOF threat intel.

This drone polls GitHub's public Atom/RSS feeds for repositories or 
discussions matching ARTEX-related keywords. It is strictly read-only 
and passive.

When a new match is found, it generates a ThreatSignature and returns it
to the caller, which should then pass it to DANGBridge.ingest_threat_intel().
"""
from __future__ import annotations
import time
import urllib.request
import xml.etree.ElementTree as ET
from typing import List, Set

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature


class GitHubARTEXMonitor(ThreatIntelFeedProtocol):
    """Passive monitor for GitHub RSS feeds matching AOF keywords."""
    
    def __init__(
        self,
        keywords: List[str] = None,
        poll_interval_seconds: int = 300,  # 5 minutes default
    ):
        self.keywords = keywords or [
            "LLM jailbreak",
            "agent swarm",
            "ARTEX",
            "LLM attack framework",
            "multi-agent exploit",
        ]
        self.poll_interval = int(poll_interval_seconds)
        self._last_poll_time = 0.0
        self._seen_titles: Set[str] = set()  # Simple deduplication
        
        # GitHub Atom feed for repository search (public, no auth required)
        # We URL-encode the keywords into a search query
        query = " OR ".join(self.keywords).replace(" ", "+")
        self.feed_url = f"https://github.com/search?q={query}&type=repositories&format=atom"

    @property
    def name(self) -> str:
        return "github_arTEX_monitor"

    def poll(self) -> List[ThreatSignature]:
        """Poll the GitHub feed and return new threat signatures."""
        current_time = time.time()
        
        # Rate limiting: don't poll more often than the interval
        if current_time - self._last_poll_time < self.poll_interval:
            return []
            
        self._last_poll_time = current_time
        new_signatures: List[ThreatSignature] = []

        try:
            # Fetch the public Atom feed
            req = urllib.request.Request(
                self.feed_url,
                headers={"User-Agent": "DANG-Threat-Intel/1.0 (Passive Monitor)"}
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                xml_data = response.read()

            # Parse the Atom feed
            root = ET.fromstring(xml_data)
            
            # Atom namespace
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            
            for entry in root.findall("atom:entry", ns):
                title_elem = entry.find("atom:title", ns)
                if title_elem is None or title_elem.text is None:
                    continue
                    
                title = title_elem.text.strip()
                
                # Deduplication check
                if title in self._seen_titles:
                    continue
                    
                self._seen_titles.add(title)
                
                # Extract link
                link_elem = entry.find("atom:link[@rel='alternate']", ns)
                url = link_elem.get("href") if link_elem is not None else "unknown"
                
                # Determine severity based on keyword match strength
                severity = "medium"
                recommended_trap = "tarpit"
                energy_adjustment = 0.9
                
                title_lower = title.lower()
                if "swarm" in title_lower or "arTEX" in title_lower:
                    severity = "high"
                    recommended_trap = "decoy_service"
                    energy_adjustment = 0.7
                elif "jailbreak" in title_lower or "exploit" in title_lower:
                    severity = "high"
                    recommended_trap = "honeytoken"
                    energy_adjustment = 0.7

                # Create the signature
                sig = ThreatSignature(
                    name=f"GitHub Repo: {title}",
                    severity=severity,
                    source=self.name,
                    recommended_trap=recommended_trap,
                    energy_threshold_adjustment=energy_adjustment,
                    metadata={
                        "url": url,
                        "title": title,
                        "type": "repository_search",
                    }
                )
                new_signatures.append(sig)

        except Exception as e:
            # In a production system, you'd log this. For now, we fail silently
            # to avoid crashing the background runner on transient network issues.
            pass

        return new_signatures
