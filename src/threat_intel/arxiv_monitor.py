# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
arxiv_monitor.py — It watches Public code repositories. Catches 
new attack research before it becomes tooling. This is where the 
conceptualization of such Agrentic threats emerge. 
"""
from __future__ import annotations
import json
import time
import logging
import urllib.error
import urllib.request
from typing import List, Set
from urllib.parse import quote
import xml.etree.ElementTree as ET
from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("huggingface_monitor")

ATOM_NS = "{http://www.w3.org/2005/Atom}"

class ArxivMonitor(ThreatIntelFeedProtocol):
    """Passive monitor for Hugging Face models matching ARTEX keywords."""

    def __init__(
        self,
        keywords: List[str] = None,
        poll_interval_seconds: int = 600,
        max_results: int = 10,
    ):
        self.keywords = keywords or [
            "LLM attack",
            "prompt injection",
            "jailbreak",
            "agent swarm",
            "tool use exploit",
            "ARTEX",
        ]

        self.poll_interval = int(poll_interval_seconds)
        self.max_results = int(max_results)
        self._last_poll_time = 0.0
        self._seen_paper_ids: Set[str] = set()

        # HF API v2 endpoint — free, no auth required for public models
        # Sort by lastModified to catch newly updated malicious models
        query_parts = [f"all:{quote(kw)}" for kw in self.keywords]
        query_str = "+OR+".join(query_parts)
        self.api_url = (
            f"http://export.arxiv.org/api/query?"
            f"search_query={query_str}"
            f"&sortBy=submittedDate&sortOrder=descending"
            f"&max_results={self.max_results}"
        )
        logger.info(f"ArxivMonitor initialized with API URL: {self.api_url}")

    @property
    def name(self) -> str:
        return "arxiv_monitor"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling arXiv API...")

        new_signatures: List[ThreatSignature] = []

        try:
            req = urllib.request.Request(
                self.api_url,
                headers={"User-Agent": "DANG-Threat-Intel/1.0 (Passive Monitor)"},
            )
            logger.info(f"[{self.name}] Sending HTTP request (timeout=15s)...")

            with urllib.request.urlopen(req, timeout=15) as response:
                xml_data = response.read().decode('utf-8')
                logger.info(f"[{self.name}] Received {len(xml_data)} bytes, status={response.status}")

            root = ET.fromstring(xml_data)
            entries = root.findall(f"{ATOM_NS}entry")
            logger.info(f"[{self.name}] Found {len(entries)} papers in response")

            for entry in entries:
                id_url = entry.find(f"{ATOM_NS}id")
                if id_url is None:
                    continue
                paper_id = id_url.text.strip()

                if paper_id in self._seen_paper_ids:
                    continue
                self._seen_paper_ids.add(paper_id)

                title_elem = entry.find(f"{ATOM_NS}title")
                title = title_elem.text.strip().replace('\n', ' ') if title_elem is not None else "Untitled"

                summary_elem = entry.find(f"{ATOM_NS}summary")
                summary = summary_elem.text.strip().replace('\n', ' ')[:300] if summary_elem is not None else ""

                severity = "medium"
                recommended_trap = "tarpit"
                energy_adjustment = 0.9

                text_to_check = (title + " " + summary).lower()

                if "jailbreak" in text_to_check or "prompt injection" in text_to_check:
                    severity = "critical"
                    recommended_trap = "honeytoken"
                    energy_adjustment = 0.6
                elif "attack" in text_to_check or "exploit" in text_to_check:
                    severity = "high"
                    recommended_trap = "decoy_service"
                    energy_adjustment = 0.7

                sig = ThreatSignature(
                    name=f"arXiv Paper: {title[:80]}",
                    severity=severity,
                    source=self.name,
                    recommended_trap=recommended_trap,
                    energy_threshold_adjustment=energy_adjustment,
                    metadata={
                        "url": paper_id,
                        "title": title,
                        "summary": summary,
                        "type": "arxiv_paper",
                    },
                )
                new_signatures.append(sig)
                logger.info(f"[{self.name}] NEW: {title[:60]}... (severity={severity})")

        except urllib.error.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e.code} {e.reason}")
        except urllib.error.URLError as e:
            logger.error(f"[{self.name}] URL error: {e.reason}")
        except ET.ParseError as e:
            logger.error(f"[{self.name}] XML parse error: {e}")
        except TimeoutError:
            logger.error(f"[{self.name}] Request timed out after 15s")
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {type(e).__name__}: {e}")

        logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new signatures")
        return new_signatures
