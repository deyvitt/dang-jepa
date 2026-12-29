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
from __future__ import annotations
import asyncio
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from dangbridge import DANGBridge
from .feed_protocol import ThreatIntelFeedProtocol, ThreatSignature
from .github_monitor import GitHubARTEXMonitor

logger = logging.getLogger("threat_intel_manager")


class ThreatIntelManager:
    """Controllable threat intel service for app integration.
    
    Usage in your app:
        manager = ThreatIntelManager(bridge=dang, loop=asyncio.get_event_loop())
        manager.register_default_drones()
        
        # Button: Start background polling
        manager.start()
        
        # Button: Poll once right now
        manager.poll_now()
        
        # Button: Stop
        manager.stop()
        
        # UI: Show status
        print(manager.status())
    """
    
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
    
    def register_default_drones(self) -> None:
        """Register the standard fleet of drones."""
        self.drones.append(GitHubARTEXMonitor(poll_interval_seconds=300))
        logger.info(f"Registered {len(self.drones)} default drone(s)")
    
    def register_drone(self, drone: ThreatIntelFeedProtocol) -> None:
        """Add a custom drone to the fleet."""
        self.drones.append(drone)
    
    def start(self) -> Dict[str, Any]:
        """Start the background polling loop. Returns status."""
        if self._running:
            return {"status": "already_running", **self.status()}
        
        if not self.drones:
            return {"status": "error", "message": "No drones registered"}
        
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name="threat-intel-runner",
            daemon=True,
        )
        self._thread.start()
        logger.info("ThreatIntelManager started")
        return {"status": "started", **self.status()}
    
    def stop(self) -> Dict[str, Any]:
        """Stop the background polling loop."""
        if not self._running:
            return {"status": "already_stopped"}
        
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._running = False
        self._thread = None
        logger.info("ThreatIntelManager stopped")
        return {"status": "stopped"}
    
    def poll_now(self) -> Dict[str, Any]:
        """Trigger an immediate poll across all drones (blocking).
        
        Use this for a "Scan Now" button. Returns the results.
        """
        if not self.drones:
            return {"status": "error", "message": "No drones registered"}
        
        results = []
        for drone in self.drones:
            try:
                # Force poll by resetting the drone's last_poll_time
                if hasattr(drone, "_last_poll_time"):
                    drone._last_poll_time = 0.0
                
                signatures = drone.poll()
                for sig in signatures:
                    try:
                        # Run the async ingest_threat_intel in the event loop
                        future = asyncio.run_coroutine_threadsafe(
                            self.bridge.ingest_threat_intel(
                                threat_signature=sig.to_dict(),
                                severity=sig.severity,
                            ),
                            self.loop,
                        )
                        result = future.result(timeout=10.0)
                        results.append({
                            "drone": drone.name,
                            "signature": sig.name,
                            "severity": sig.severity,
                            "bridge_result": result,
                        })
                        self._total_signatures_processed += 1
                    except Exception as e:
                        self._errors.append(f"{drone.name}: {e}")
                        results.append({
                            "drone": drone.name,
                            "signature": sig.name,
                            "error": str(e),
                        })
                
                if not signatures:
                    results.append({
                        "drone": drone.name,
                        "status": "no_new_signatures",
                    })
            except Exception as e:
                self._errors.append(f"{drone.name}: {e}")
                results.append({"drone": drone.name, "error": str(e)})
        
        self._last_poll_time = time.time()
        return {
            "status": "polled",
            "results": results,
            "total_processed": self._total_signatures_processed,
        }
    
    def status(self) -> Dict[str, Any]:
        """Return current status for UI display."""
        return {
            "running": self._running,
            "drones": [d.name for d in self.drones],
            "poll_interval_seconds": self.poll_interval,
            "last_poll_time": self._last_poll_time,
            "total_signatures_processed": self._total_signatures_processed,
            "recent_errors": self._errors[-5:],  # last 5 errors
            "energy_threshold": self.bridge._jepa_energy_threshold_param.value,
            "spawn_demand": self.bridge._spawn_demand_param.value,
        }
    
    def _run_loop(self) -> None:
        """Background thread: polls drones periodically."""
        while not self._stop_event.is_set():
            try:
                self.poll_now()
            except Exception as e:
                self._errors.append(f"loop: {e}")
                logger.error(f"Poll loop error: {e}")
            
            # Sleep in small increments so stop() is responsive
            for _ in range(self.poll_interval):
                if self._stop_event.is_set():
                    break
                time.sleep(1.0)
