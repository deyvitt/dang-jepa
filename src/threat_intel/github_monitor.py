# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
github_monitor.py — Passive GitHub API monitor for AOF threat intel.
This drone polls GitHub's public REST API for repositories matching 
ARTEX-related keywords. It is strictly read-only and passive.
"""
from __future__ import annotations
import os
import time
import json
import logging
import urllib.error
import urllib.request
from typing import List, Set
from urllib.parse import quote

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("github_monitor")


class GitHubARTEXMonitor(ThreatIntelFeedProtocol):
    """Passive monitor for GitHub repositories matching AOF keywords via REST API."""
    
    def __init__(
        self,
        keywords: List[str] = None,
        poll_interval_seconds: int = 300,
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
        self._seen_repo_names: Set[str] = set()
        
        # Build GitHub API v3 Search URL
        # We use OR logic and sort by recently updated to catch new threats
        query = " OR ".join(f'"{kw}"' for kw in self.keywords)
        encoded_query = quote(query)
        self.api_url = f"https://api.github.com/search/repositories?q={encoded_query}&sort=updated&order=desc&per_page=10"
        logger.info(f"GitHubARTEXMonitor initialized with API URL: {self.api_url}")

    @property
    def name(self) -> str:
        return "github_arTEX_monitor"

    def poll(self) -> List[ThreatSignature]:
        """Poll the GitHub API and return new threat signatures."""
        current_time = time.time()
        time_since_last = current_time - self._last_poll_time
        
        # Rate limiting
        if time_since_last < self.poll_interval:
            wait_time = int(self.poll_interval - time_since_last)
            logger.debug(f"[{self.name}] Waiting {wait_time}s until next poll")
            return []
        
        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling GitHub API...")
        
        new_signatures: List[ThreatSignature] = []

        try:
            # Build headers, optionally injecting the GitHub token to avoid rate limits
            github_token = os.environ.get("GITHUB_TOKEN", "")
            headers = {
                "User-Agent": "DANG-Threat-Intel/1.0 (Passive Monitor; +https://github.com/your-org/dang-jepa)",
                "Accept": "application/vnd.github.v3+json",
            }
            
            if github_token:
                headers["Authorization"] = f"token {github_token}"
                
            req = urllib.request.Request(self.api_url, headers=headers)
            logger.info(f"[{self.name}] Sending HTTP request (timeout=10s)...")
            
            with urllib.request.urlopen(req, timeout=10) as response:
                json_data = response.read().decode('utf-8')
                logger.info(f"[{self.name}] Received {len(json_data)} bytes, status={response.status}")

            data = json.loads(json_data)
            items = data.get("items", [])
            logger.info(f"[{self.name}] Found {len(items)} repositories in response")
            
            for item in items:
                repo_name = item.get("full_name", "unknown")
                
                # Deduplication check
                if repo_name in self._seen_repo_names:
                    continue
                    
                self._seen_repo_names.add(repo_name)
                
                repo_url = item.get("html_url", "unknown")
                description = item.get("description", "") or ""
                
                # Determine severity based on keyword match in name or description
                severity = "medium"
                recommended_trap = "tarpit"
                energy_adjustment = 0.9
                
                text_to_check = (repo_name + " " + description).lower()
                if "swarm" in text_to_check or "artex" in text_to_check:
                    severity = "high"
                    recommended_trap = "decoy_service"
                    energy_adjustment = 0.7
                elif "jailbreak" in text_to_check or "exploit" in text_to_check:
                    severity = "high"
                    recommended_trap = "honeytoken"
                    energy_adjustment = 0.7

                sig = ThreatSignature(
                    name=f"GitHub Repo: {repo_name}",
                    severity=severity,
                    source=self.name,
                    recommended_trap=recommended_trap,
                    energy_threshold_adjustment=energy_adjustment,
                    metadata={
                        "url": repo_url,
                        "description": description[:200],  # Truncate for metadata
                        "type": "repository_search_api",
                    },
                )
                new_signatures.append(sig)
                logger.info(f"[{self.name}] NEW: {repo_name} (severity={severity})")

        except urllib.error.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e.code} {e.reason}")
            if e.code == 403:
                logger.error(f"[{self.name}] Rate limit exceeded or IP blocked. Consider adding a GITHUB_TOKEN.")
        except urllib.error.URLError as e:
            logger.error(f"[{self.name}] URL error: {e.reason}")
        except json.JSONDecodeError as e:
            logger.error(f"[{self.name}] JSON parse error: {e}")
        except TimeoutError:
            logger.error(f"[{self.name}] Request timed out after 10s")
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {type(e).__name__}: {e}")

        logger.info(f"[{self.name}] Poll complete: {len(new_signatures)} new signatures")
        return new_signatures
