# src/threat_intel/manager.py

# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
manager.py — Controllable wrapper around the ThreatIntelRunner.

Exposes start/stop/poll_now/status so an app can wire buttons to it
instead of requiring the user to manage a separate CLI process.
Runs the polling loop in a background thread so it doesn't block
the main app's event loop.
"""
# src/threat_intel/manager.py
from __future__ import annotations
import asyncio
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Type

from dangbridge import DANGBridge
from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature

logger = logging.getLogger("threat_intel_manager")


# ═══════════════════════════════════════════════════════════════════════
# DRONE TEMPLATE REGISTRY — discoverable drone classes
# ═══════════════════════════════════════════════════════════════════════

DRONE_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register_drone_template(
    template_name: str,
    drone_class: Type[ThreatIntelFeedProtocol],
    description: str,
    default_config: Dict[str, Any],
    config_schema: Dict[str, Dict[str, Any]],
) -> None:
    """Register a drone template so it can be spawned via the API/UI."""
    DRONE_REGISTRY[template_name] = {
        "class": drone_class,
        "description": description,
        "default_config": default_config,
        "config_schema": config_schema,
    }
    logger.info(f"Drone template registered: {template_name}")

# Auto-register the built-in drones
# ── Drone #1: Github Monitor ──
try:
    from .github_monitor import GitHubARTEXMonitor
    register_drone_template(
        template_name="github_arTEX",
        drone_class=GitHubARTEXMonitor,
        description="Polls GitHub for ARTEX/swarm/jailbreak repositories",
        default_config={"poll_interval_seconds": 300, "keywords": None},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "keywords": {"type": "list[str]", "optional": True},
        },
    )
except ImportError as e:
    logger.warning(f"GitHubARTEXMonitor not available: {e}")


# ── Drone #2: National Vulnerability Database Monitor ──
try:
    from .nvd_monitor import NVDCVEFeedMonitor
    register_drone_template(
        template_name="nvd_cve",
        drone_class=NVDCVEFeedMonitor,
        description="Polls NVD for new AI/Agent CVEs (LLM, RCE, prompt injection)",
        default_config={"poll_interval_seconds": 300, "keywords": None},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "keywords": {"type": "list[str]", "optional": True},
        },
    )
except ImportError as e:
    logger.warning(f"NVDCVEFeedMonitor not available: {e}")


# ── Drone #3: Honeypot Monitor : Monitoring local log files ──
try:
    from .honeypot_monitor import LocalHoneypotMonitor
    register_drone_template(
        template_name="local_honeypot",
        drone_class=LocalHoneypotMonitor,
        description="Watches a local log file for real attack attempts",
        default_config={"log_file_path": "./honeypot_access.log", "poll_interval_seconds": 10},
        config_schema={
            "log_file_path": {"type": "str"},
            "poll_interval_seconds": {"type": "int", "min": 1, "max": 3600},
        },
    )
except ImportError as e:
    logger.warning(f"LocalHoneypotMonitor not available: {e}")


# ── Drone #4: Hugging Face Monitor ──
try:
    from .huggingface_monitor import HuggingFaceMonitor
    register_drone_template(
        template_name="huggingface",
        drone_class=HuggingFaceMonitor,
        description="Scans Hugging Face Hub for malicious LLMs, jailbreak datasets, and red-team tools",
        default_config={"poll_interval_seconds": 300, "keywords": None},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "keywords": {"type": "list[str]", "optional": True},
        },
    )
except ImportError as e:
    logger.warning(f"HuggingFaceMonitor not available: {e}")


# ── Drone #5: arXiv Monitor ──
try:
    from .arxiv_monitor import ArxivMonitor
    register_drone_template(
        template_name="arxiv",
        drone_class=ArxivMonitor,
        description="Monitors arXiv for new LLM attack research papers (research-to-weapon pipeline)",
        default_config={"poll_interval_seconds": 600, "keywords": None, "max_results": 10},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "keywords": {"type": "list[str]", "optional": True},
            "max_results": {"type": "int", "min": 1, "max": 100},
        },
    )
except ImportError as e:
    logger.warning(f"ArxivMonitor not available: {e}")


# ── Drone #6: CISA KEV Monitor ──
try:
    from .cisa_kev_monitor import CisaKevMonitor
    register_drone_template(
        template_name="cisa_kev",
        drone_class=CisaKevMonitor,
        description="Monitors CISA's Known Exploited Vulnerabilities catalog — highest-signal CVE feed (actively exploited in the wild)",
        default_config={"poll_interval_seconds": 3600, "lookback_days": 7},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "lookback_days": {"type": "int", "min": 1, "max": 365},
        },
    )
except ImportError as e:
    logger.warning(f"CisaKevMonitor not available: {e}")


# ── Drone #7: MSRC Tracker (Microsoft) ──
try:
    from .ms_tracker import MSTracker
    register_drone_template(
        template_name="ms_tracker",
        drone_class=MSTracker,
        description="Monitors Microsoft Security Response Center (MSRC) for Windows, Exchange, AD, Azure, SharePoint, SQL Server CVEs",
        default_config={"poll_interval_seconds": 300, "max_lookback_hours": 24},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "max_lookback_hours": {"type": "int", "min": 1, "max": 168},
        },
    )
except ImportError as e:
    logger.warning(f"MSTracker not available: {e}")


# ── Drone #8: WPSTracker (WordPress) ──
try:
    from .wps_tracker import WPSTracker
    register_drone_template(
        template_name="wps_tracker",
        drone_class=WPSTracker,
        description="Monitors WordPress.org Security and Wordfence feeds for Core, WooCommerce, Plugin, and Theme vulnerabilities",
        default_config={"poll_interval_seconds": 600, "max_lookback_hours": 48},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "max_lookback_hours": {"type": "int", "min": 1, "max": 168},
        },
    )
except ImportError as e:
    logger.warning(f"WPSTracker not available: {e}")


# ── Drone #9: LinuxTracker ──
try:
    from .linux_tracker import LinuxTracker
    register_drone_template(
        template_name="linux_tracker",
        drone_class=LinuxTracker,
        description="Monitors Ubuntu USN and Red Hat CVE feeds for Linux Kernel, sudo, OpenSSH, and Docker vulnerabilities",
        default_config={"poll_interval_seconds": 600, "max_lookback_hours": 48},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "max_lookback_hours": {"type": "int", "min": 1, "max": 168},
        },
    )
except ImportError as e:
    logger.warning(f"LinuxTracker not available: {e}")


# ── Drone #10: CloudTracker ──
try:
    from .cloud_tracker import CloudTracker
    register_drone_template(
        template_name="cloud_tracker",
        drone_class=CloudTracker,
        description="Monitors AWS, Azure, and GCP security bulletins for IAM, S3, Metadata, and Serverless vulnerabilities",
        default_config={"poll_interval_seconds": 600, "max_lookback_hours": 48},
        config_schema={
            "poll_interval_seconds": {"type": "int", "min": 60, "max": 86400},
            "max_lookback_hours": {"type": "int", "min": 1, "max": 168},
        },
    )
except ImportError as e:
    logger.warning(f"CloudTracker not available: {e}")


# ═══════════════════════════════════════════════════════════════════════
# THE MANAGER
# ═══════════════════════════════════════════════════════════════════════
class ThreatIntelManager:
    """Controllable threat intel service with dynamic drone management."""
    
    def __init__(
        self,
        bridge: DANGBridge,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        poll_interval_seconds: int = 60,
    ):
        self.bridge = bridge
        self.loop = loop or asyncio.get_event_loop()
        self.poll_interval = int(poll_interval_seconds)
        self.drones: List[ThreatIntelFeedProtocol] = []
        
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._last_poll_time: Optional[float] = None
        self._total_signatures_processed = 0
        self._errors: List[str] = []
        self._drone_stats: Dict[str, Dict[str, Any]] = {}

        # Manual Launch Honeypot_Monitor
        self._paused_templates = ["local_honeypot"]  # Templates that require user config
    
    def list_paused_drones(self) -> List[Dict[str, Any]]:
        """List drone templates that are available but not yet spawned."""
        paused = []
        for template_name in self._paused_templates:
            if template_name in DRONE_REGISTRY:
                template = DRONE_REGISTRY[template_name]
                # Check if already spawned
                already_spawned = any(
                    getattr(d, '_instance_name', d.name) == template_name
                    for d in self.drones
                )
                if not already_spawned:
                    paused.append({
                        "template_name": template_name,
                        "description": template["description"],
                        "default_config": template["default_config"],
                        "config_schema": template["config_schema"],
                        "status": "paused",
                        "reason": "Requires configuration (e.g., log file path)",
                    })
        return paused

    def activate_paused_drone(
        self,
        template_name: str,
        config: Optional[Dict[str, Any]] = None,
        instance_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Activate a paused drone with the provided config."""
        if template_name not in self._paused_templates:
            return {"status": "error", "message": f"Template {template_name} is not in paused list"}
    
        # Spawn the drone
        result = self.spawn_drone(
            template_name=template_name,
            instance_name=instance_name,
            config=config,
        )
        
        if result.get("status") == "spawned":
            # Remove from paused list
            if template_name in self._paused_templates:
                self._paused_templates.remove(template_name)
            logger.info(f"Paused drone activated: {template_name}")
        
        return result

    def register_default_drones(self) -> None:
        """Register the standard fleet (called once at startup).
        
        All 6 drones auto-spawn so the system is fully armed the moment
        app.py boots. Users can still remove or add more via the UI.
        """
        # Drone #1: GitHub — new ARTEX/swarm/jailbreak repos
        if "github_arTEX" in DRONE_REGISTRY:
            self.spawn_drone("github_arTEX", instance_name="github_default")
        
        # Drone #2: NVD — new AI/Agent CVEs
        if "nvd_cve" in DRONE_REGISTRY:
            self.spawn_drone("nvd_cve", instance_name="nvd_default")
        
        # Drone #3: Honeypot — local log watcher (commented out by default
        # since you need a log file to watch first)
        # if "local_honeypot" in DRONE_REGISTRY:
        #     self.spawn_drone("local_honeypot", instance_name="honeypot_default")
        
        # Drone #4: Hugging Face — malicious LLMs & jailbreak datasets
        if "huggingface" in DRONE_REGISTRY:
            self.spawn_drone("huggingface", instance_name="huggingface_default")
        
        # Drone #5: arXiv — research-to-weapon pipeline
        if "arxiv" in DRONE_REGISTRY:
            self.spawn_drone("arxiv", instance_name="arxiv_default")
        
        # Drone #6: CISA KEV — actively exploited CVEs
        if "cisa_kev" in DRONE_REGISTRY:
            self.spawn_drone("cisa_kev", instance_name="cisa_kev_default")

        # Drone #7: MSRC — Microsoft vulnerabilities (critical for enterprise defense)
        if "ms_tracker" in DRONE_REGISTRY:
            self.spawn_drone("ms_tracker", instance_name="ms_default")

        # Drone #8: WPS — WordPress vulnerabilities (critical for web defense)
        if "wps_tracker" in DRONE_REGISTRY:
            self.spawn_drone("wps_tracker", instance_name="wps_default")
        
        # Drone #9: Linux — Linux kernel and distro vulnerabilities
        if "linux_tracker" in DRONE_REGISTRY:
            self.spawn_drone("linux_tracker", instance_name="linux_default")
        
        # Drone #10: Cloud — AWS/GCP/Azure infrastructure vulnerabilities
        if "cloud_tracker" in DRONE_REGISTRY:
            self.spawn_drone("cloud_tracker", instance_name="cloud_default")

        logger.info(f"Default fleet registered: {len(self.drones)} drone(s)")
    
    def spawn_drone(
        self,
        template_name: str,
        instance_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Spawn a new drone from a template. Returns status dict."""
        template = DRONE_REGISTRY.get(template_name)
        if template is None:
            return {"status": "error", "message": f"Unknown template: {template_name}"}
        
        # Merge config with defaults
        final_config = dict(template["default_config"])
        if config:
            final_config.update(config)
        
        # For honeypot, inject the bridge
        if template_name == "local_honeypot":
            final_config["bridge"] = self.bridge
        
        try:
            drone = template["class"](**final_config)
        except Exception as e:
            return {"status": "error", "message": f"Failed to instantiate: {e}"}
        
        # Ensure unique instance name
        if instance_name is None:
            instance_name = f"{template_name}_{len(self.drones)}"
        
        # Check for duplicate names using _instance_name or fallback to .name
        if any(getattr(d, '_instance_name', d.name) == instance_name for d in self.drones):
            return {"status": "error", "message": f"Drone name already exists: {instance_name}"}
        
        # Attach instance_name to the drone object (avoids overwriting @property)
        drone._instance_name = instance_name
        
        self.drones.append(drone)
        self._drone_stats[instance_name] = {
            "template": template_name,
            "spawned_at": time.time(),
            "signatures_processed": 0,
            "last_poll": None,
            "errors": [],
        }
        
        logger.info(f"Drone spawned: {instance_name} (template={template_name})")
        return {
            "status": "spawned",
            "instance_name": instance_name,
            "template": template_name,
            "total_drones": len(self.drones),
        }
    
    def remove_drone(self, instance_name: str) -> Dict[str, Any]:
        """Remove a drone by instance name."""
        for i, drone in enumerate(self.drones):
            if getattr(drone, '_instance_name', drone.name) == instance_name:
                self.drones.pop(i)
                self._drone_stats.pop(instance_name, None)
                logger.info(f"Drone removed: {instance_name}")
                return {"status": "removed", "instance_name": instance_name}
        return {"status": "error", "message": f"Drone not found: {instance_name}"}
    
    def get_drone(self, instance_name: str) -> Optional[ThreatIntelFeedProtocol]:
        """Get a drone by instance name."""
        for drone in self.drones:
            if getattr(drone, '_instance_name', drone.name) == instance_name:
                return drone
        return None
    
    def list_drones(self) -> List[Dict[str, Any]]:
        """List all registered drones with their status."""
        result = []
        for drone in self.drones:
            instance_name = getattr(drone, '_instance_name', drone.name)
            stats = self._drone_stats.get(instance_name, {})
            result.append({
                "name": instance_name,
                "template": stats.get("template", "unknown"),
                "poll_interval": getattr(drone, "poll_interval", None),
                "last_poll": stats.get("last_poll"),
                "signatures_processed": stats.get("signatures_processed", 0),
                "recent_errors": stats.get("errors", [])[-3:],
            })
        return result
    
    def list_templates(self) -> Dict[str, Dict[str, Any]]:
        """List all available drone templates."""
        return {
            name: {
                "description": t["description"],
                "default_config": t["default_config"],
                "config_schema": t["config_schema"],
            }
            for name, t in DRONE_REGISTRY.items()
        }
    
    # ── Background polling (unchanged) ──
    def start(self) -> Dict[str, Any]:
        if self._running:
            return {"status": "already_running"}
        if not self.drones:
            return {"status": "error", "message": "No drones registered"}
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="threat-intel-runner", daemon=True)
        self._thread.start()
        logger.info("ThreatIntelManager started")
        return {"status": "started"}
    
    def stop(self) -> Dict[str, Any]:
        if not self._running:
            return {"status": "already_stopped"}
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._running = False
        self._thread = None
        logger.info("ThreatIntelManager stopped")
        return {"status": "stopped"}
    
    def poll_now(self, instance_name: Optional[str] = None) -> Dict[str, Any]:
        """Poll one drone (by name) or all drones."""
        targets = [self.get_drone(instance_name)] if instance_name else self.drones
        targets = [d for d in targets if d is not None]
        
        if not targets:
            return {"status": "error", "message": "No drones to poll"}
        
        results = []
        for drone in targets:
            drone_instance_name = getattr(drone, '_instance_name', drone.name)
            try:
                if hasattr(drone, "_last_poll_time"):
                    drone._last_poll_time = 0.0
                signatures = drone.poll()
                for sig in signatures:
                    try:
                        future = asyncio.run_coroutine_threadsafe(
                            self.bridge.ingest_threat_intel(
                                threat_signature=sig.to_dict(),
                                severity=sig.severity,
                            ),
                            self.loop,
                        )
                        future.result(timeout=10.0)
                        self._total_signatures_processed += 1
                        self._drone_stats.setdefault(drone_instance_name, {})
                        self._drone_stats[drone_instance_name]["signatures_processed"] = \
                            self._drone_stats[drone_instance_name].get("signatures_processed", 0) + 1
                    except Exception as e:
                        self._errors.append(f"{drone.name}: {e}")
                
                self._drone_stats.setdefault(drone_instance_name, {})
                self._drone_stats[drone_instance_name]["last_poll"] = time.time()
                results.append({
                    "drone": drone_instance_name,
                    "new_signatures": len(signatures),
                })
            except Exception as e:
                self._errors.append(f"{drone_instance_name}: {e}")
                results.append({"drone": drone_instance_name, "error": str(e)})
        
        self._last_poll_time = time.time()
        return {"status": "polled", "results": results}
    
    def status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "drones": self.list_drones(),
            "available_templates": list(DRONE_REGISTRY.keys()),
            "poll_interval_seconds": self.poll_interval,
            "last_poll_time": self._last_poll_time,
            "total_signatures_processed": self._total_signatures_processed,
            "recent_errors": self._errors[-5:],
            "energy_threshold": self.bridge._jepa_energy_threshold_param.value,
            "spawn_demand": self.bridge._spawn_demand_param.value,
        }
    
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_now()
            except Exception as e:
                self._errors.append(f"loop: {e}")
            for _ in range(self.poll_interval):
                if self._stop_event.is_set():
                    break
                time.sleep(1.0)
