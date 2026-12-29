# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
runner.py — Background scheduler for threat intel drones.

This module runs asynchronously, polling registered drones and feeding
new ThreatSignatures into the DANGBridge for preemptive calibration.
"""
from __future__ import annotations
import asyncio
import logging
from typing import List

from src.brain_interface import MockMesh
from dangbridge import DANGBridge
from .github_monitor import GitHubARTEXMonitor
from .feed_protocol import ThreatIntelFeedProtocol

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("threat_intel_runner")


class ThreatIntelRunner:
    """Manages a fleet of passive reconnaissance drones."""
    
    def __init__(self, bridge: DANGBridge):
        self.bridge = bridge
        self.drones: List[ThreatIntelFeedProtocol] = []
        self._running = False

    def register_drone(self, drone: ThreatIntelFeedProtocol):
        """Add a drone to the monitoring fleet."""
        self.drones.append(drone)
        logger.info(f"Registered drone: {drone.name}")

    async def run(self, poll_interval_seconds: int = 60):
        """Start the background polling loop."""
        self._running = True
        logger.info("Threat Intel Runner started. Listening for AOF signals...")
        
        while self._running:
            for drone in self.drones:
                try:
                    signatures = drone.poll()
                    for sig in signatures:
                        logger.info(f"Drone '{drone.name}' detected: {sig.name} (Severity: {sig.severity})")
                        
                        # Radio back to the castle
                        result = await self.bridge.ingest_threat_intel(
                            threat_signature=sig.to_dict(),
                            severity=sig.severity,
                        )
                        
                        logger.info(
                            f"Bridge calibrated. New energy threshold: {result.get('new_energy_threshold', 'N/A')}"
                        )
                except Exception as e:
                    logger.error(f"Drone {drone.name} failed: {e}")
            
            # Wait before next poll cycle
            await asyncio.sleep(poll_interval_seconds)

    def stop(self):
        """Stop the background loop."""
        self._running = False
        logger.info("Threat Intel Runner stopped.")


async def main():
    """Example usage of the Threat Intel Runner."""
    # 1. Initialize the core defensive bridge
    mesh = MockMesh()
    bridge = DANGBridge(mesh=mesh, state_dir="./dang_threat_state")
    
    # 2. Initialize the runner and register drones
    runner = ThreatIntelRunner(bridge)
    
    # Register the GitHub monitor (polls every 5 minutes internally)
    github_drone = GitHubARTEXMonitor(poll_interval_seconds=300)
    runner.register_drone(github_drone)
    
    # 3. Start the runner (polls all drones every 60 seconds)
    try:
        await runner.run(poll_interval_seconds=60)
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
        runner.stop()


if __name__ == "__main__":
    asyncio.run(main())
