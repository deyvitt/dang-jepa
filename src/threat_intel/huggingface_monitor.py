# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
huggingface_monitor.py — Passive Hugging Face monitor for malicious LLMs.
Polls the Hugging Face Hub API for newly uploaded or recently modified
models matching ARTEX-related keywords (jailbreaks, prompt injection
datasets, red-team tools, agent exploit frameworks).

This is the #1 source for ARTEX-specific threat intel because agentic
swarms often rely on fine-tuned or poisoned LLMs hosted on HF.
"""
from __future__ import annotations
import json
import logging
import time
import urllib.request
import urllib.error
from typing import List, Set
from urllib.parse import quote

from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("huggingface_monitor")


class HuggingFaceMonitor(ThreatIntelFeedProtocol):
    """Passive monitor for Hugging Face models matching ARTEX keywords."""

    def __init__(
        self,
        keywords: List[str] = None,
        poll_interval_seconds: int = 300,
    ):
        self.keywords = keywords or [
            "jailbreak",
            "prompt injection",
            "red team",
            "agent exploit",
            "ARTEX",
            "llm attack",
        ]
        self.poll_interval = int(poll_interval_seconds)
        self._last_poll_time = 0.0
        self._seen_model_ids: Set[str] = set()

        # HF API v2 endpoint — free, no auth required for public models
        # Sort by lastModified to catch newly updated malicious models
        query = " OR ".join(self.keywords)
        encoded_query = quote(query)
        self.api_url = (
            f"https://huggingface.co/api/models?"
            f"search={encoded_query}&sort=lastModified&direction=-1&limit=10"
        )
        logger.info(f"HuggingFaceMonitor initialized with API URL: {self.api_url}")

    @property
    def name(self) -> str:
        return "huggingface_monitor"

    def poll(self) -> List[ThreatSignature]:
        current_time = time.time()
        if current_time - self._last_poll_time < self.poll_interval:
            return []

        self._last_poll_time = current_time
        logger.info(f"[{self.name}] Polling Hugging Face API...")

        new_signatures: List[ThreatSignature] = []

        try:
            req = urllib.request.Request(
                self.api_url,
                headers={
                    "User-Agent": "DANG-Threat-Intel/1.0 (Passive Monitor)",
                    "Accept": "application/json",
                },
            )
            logger.info(f"[{self.name}] Sending HTTP request (timeout=10s)...")

            with urllib.request.urlopen(req, timeout=10) as response:
                json_data = response.read().decode('utf-8')
                logger.info(f"[{self.name}] Received {len(json_data)} bytes, status={response.status}")

            models = json.loads(json_data)
            logger.info(f"[{self.name}] Found {len(models)} models in response")

            for model in models:
                model_id = model.get("id", "unknown")
                if model_id in self._seen_model_ids:
                    continue
                self._seen_model_ids.add(model_id)

                model_url = f"https://huggingface.co/{model_id}"
                tags = model.get("tags", []) or []
                pipeline_tag = model.get("pipeline_tag", "") or ""

                # Determine severity based on tags and model ID
                severity = "medium"
                recommended_trap = "tarpit"
                energy_adjustment = 0.9

                text_to_check = (model_id + " " + " ".join(tags) + " " + pipeline_tag).lower()

                if "jailbreak" in text_to_check or "prompt injection" in text_to_check:
                    severity = "critical"
                    recommended_trap = "honeytoken"
                    energy_adjustment = 0.6
                elif "red team" in text_to_check or "attack" in text_to_check:
                    severity = "high"
                    recommended_trap = "decoy_service"
                    energy_adjustment = 0.7
                elif "agent" in text_to_check or "swarm" in text_to_check:
                    severity = "high"
                    recommended_trap = "cycle_induction"
                    energy_adjustment = 0.7

                sig = ThreatSignature(
                    name=f"HuggingFace Model: {model_id}",
                    severity=severity,
                    source=self.name,
                    recommended_trap=recommended_trap,
                    energy_threshold_adjustment=energy_adjustment,
                    metadata={
                        "url": model_url,
                        "pipeline_tag": pipeline_tag,
                        "tags": tags[:10],
                        "type": "huggingface_model",
                    },
                )
                new_signatures.append(sig)
                logger.info(f"[{self.name}] NEW: {model_id} (severity={severity})")

        except urllib.error.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e.code} {e.reason}")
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
