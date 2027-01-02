# app.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
app.py — Professional DANG-JEPA reference application.
This is a sample implementation to showcase DANG-JEPA functionality.
Developers who clone this repo can modify it to suit their needs.
"""

import os
import sys
import uuid
import time
import asyncio
import logging
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager
from src.tcp_decoy import start_all_tcp_decoys, stop_all_tcp_decoys

# ── LOAD ENVIRONMENT VARIABLES ──────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()  # This automatically reads the .env file into os.environ
# ────────────────────────────────────────────────────────────────────

# ── BRAIN SDK PATH CONFIGURATION ──────────────────────────────────────
# Update this path to point to your actual BRAIN SDK folder
BRAIN_SDK_PATH = "/home/baby-bionn/BRAIN_SDK"

if os.path.exists(BRAIN_SDK_PATH) and BRAIN_SDK_PATH not in sys.path:
    sys.path.insert(0, BRAIN_SDK_PATH)
    print(f"✅ Added BRAIN SDK to sys.path: {BRAIN_SDK_PATH}")
else:
    print(f"⚠️ BRAIN SDK path not found or already in sys.path: {BRAIN_SDK_PATH}")
# ──────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

# DANG-JEPA Imports
from dangbridge import DANGBridge, BRAIN_AVAILABLE
from src.parser import AttackerProbe
from src.threat_intel.manager import ThreatIntelManager

# GAP 1: Behavioral encoder
from src.behavioral_encoder import BehavioralProbeEncoder

# GAP 3: Injection layer
from src.injection_layer import InjectionLayer

# For Live Reporting
from src.incident_store import IncidentStore, Incident, GeoIPEnricher
from src.webhook_manager import WebhookManager
from src.reporting_api import router as reporting_router
from src.session_tracker import SessionTracker
from src.injection_payloads import (
    select_goal_hijack_payload,
    select_blind_spot_payload,
    select_tarpit_payload,
    format_hidden_payload,
)
# Trapman Endless Maze Integration
from src.trapman_maze import generate_maze_response, generate_maze_html

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("dang_app")

# ── Global State ──────────────────────────────────────────────────────
STATE_DIR = "./dang_state"

# GAP 2: Use real BRAIN SDK if available, else fallback to MockMesh
if BRAIN_AVAILABLE:
    try:
        from brain.core.mesh import TreeRootMesh
        mesh = TreeRootMesh()
        logger.info("✅ Using REAL BRAIN SDK (TreeRootMesh)")
    except Exception as e:
        logger.warning(f"⚠️ BRAIN SDK import failed: {e}, falling back to MockMesh")
        from src.brain_interface import MockMesh
        mesh = MockMesh()
else:
    from src.brain_interface import MockMesh
    mesh = MockMesh()
    logger.info("⚠️ BRAIN SDK not available, using MockMesh")

# GAP 1: Initialize the learned behavioral encoder
behavioral_encoder = BehavioralProbeEncoder(output_dim=256, min_training_samples=50)

# Initialize DANGBridge with the learned encoder
dang = DANGBridge(
    mesh=mesh,
    encoder=behavioral_encoder,  # ← Wired!
    state_dir=STATE_DIR,
)

# GAP 3: Initialize the injection layer
injection = InjectionLayer()

# Reporting infrastructure
incident_store = IncidentStore()
geoip_enricher = GeoIPEnricher()
webhook_manager = WebhookManager()
# Session tracker for two-phase deception
session_tracker = SessionTracker()

# Threat intel manager
manager = ThreatIntelManager(bridge=dang, poll_interval_seconds=60)
manager.register_default_drones()

# ── Lifespan Management ───────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background services on boot, clean up on shutdown."""
    logger.info("🚀 Starting DANG-JEPA Defensive System...")
    logger.info(f"   Behavioral encoder: {'trained' if behavioral_encoder._trained else 'warming up'}")
    logger.info(f"   BRAIN SDK: {'✅ available' if BRAIN_AVAILABLE else '⚠️ not available'}")
    logger.info(f"   Injection layer: ✅ ready")

    manager.start()
    logger.info("✅ Threat Intel drones are now patrolling in the background.")

    # ── 🎣 Start TCP Decoy Fleet (Option B) ──
    tcp_servers = await start_all_tcp_decoys()
    logger.info(f"🎣 TCP Decoy Fleet active: {len(tcp_servers)} phantom services")

    yield

    # ── Shutdown ──
    logger.info("🛑 Shutting down DANG-JEPA...")
    
    # Stop TCP decoys first
    await stop_all_tcp_decoys(tcp_servers)
    
    manager.stop()
    # Save encoder state on shutdown    
    behavioral_encoder.save(os.path.join(STATE_DIR, "behavioral_encoder.pt"))
    logger.info("✅ Clean shutdown complete.")

app = FastAPI(
    title="DANG-JEPA Defense API",
    description="Decentralized ARTEX Nullifier Guard — Behavioral Prediction & Deception (All Gaps Closed)",
    version="2.0.0",
    lifespan=lifespan,
)

# Register the reporting API router
app.include_router(reporting_router)

# ── Pydantic Models for API Validation ────────────────────────────────
class ProbeRequest(BaseModel):
    probe_id: str = Field(..., description="Unique identifier for this probe")
    timestamp: float = Field(..., description="Unix timestamp")
    src_ip: str = Field(..., description="Source IP address")
    target_asset: str = Field(..., description="Targeted endpoint or asset")
    features: dict = Field(default_factory=dict, description="Behavioral features")
    synapse_keys: list = Field(default_factory=list, description="List of [src, target] tuples")
    user_id: str = "attacker"
    session_id: Optional[str] = None

class SpawnDroneRequest(BaseModel):
    template_name: str = Field(..., description="Drone template to spawn (e.g., github_arTEX, nvd_cve, local_honeypot)")
    instance_name: Optional[str] = Field(None, description="Optional custom name for this drone instance")
    config: Optional[Dict[str, Any]] = Field(None, description="Optional config overrides for the drone")

class ActivateDroneRequest(BaseModel):
    config: Optional[Dict[str, Any]] = None
    instance_name: Optional[str] = None

# ── Web Dashboard (The "Professional" UI) ─────────────────────────────
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DANG-JEPA Command Center</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script>
        tailwind.config = { theme: { extend: { colors: { dang: { 900: '#0f172a', 800: '#1e293b', accent: '#10b981', danger: '#ef4444', warning: '#f59e0b' } } } } }
    </script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');
        body { font-family: 'JetBrains Mono', monospace; }
        .pulse { animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite; }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: .5; } }
    </style>
</head>
<body class="bg-dang-900 text-gray-200 min-h-screen p-8">
    <div class="max-w-5xl mx-auto">
        <header class="mb-8 border-b border-gray-700 pb-4 flex justify-between items-center">
            <div>
                <h1 class="text-3xl font-bold text-dang-accent">DANG-JEPA</h1>
                <p class="text-gray-400 text-sm mt-1">Decentralized ARTEX Nullifier Guard — Command Center v2.0</p>
            </div>
            <div class="flex items-center gap-2">
                <span class="w-3 h-3 bg-dang-accent rounded-full pulse"></span>
                <span class="text-dang-accent text-sm font-bold">SYSTEM ONLINE</span>
            </div>
        </header>

        <!-- Notification Banner for Paused Drones -->
        <div id="paused-banner" class="hidden mb-6 bg-dang-warning/20 border border-dang-warning rounded-lg p-4">
            <div class="flex items-start gap-3">
                <span class="text-2xl">⚠️</span>
                <div class="flex-1">
                    <h3 class="font-bold text-dang-warning">Paused Drones Available</h3>
                    <p class="text-sm text-gray-300 mt-1">You have drone templates that require configuration before they can start monitoring.</p>
                    <button onclick="scrollToPaused()" class="mt-2 bg-dang-warning hover:bg-yellow-600 text-dang-900 font-bold py-2 px-4 rounded text-sm transition-colors">
                        Configure Now →
                    </button>
                </div>
            </div>
        </div>

        <!-- Metrics Grid -->
        <div class="grid grid-cols-1 md:grid-cols-4 gap-6 mb-8">
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Energy Threshold</h3>
                <p id="energy-threshold" class="text-3xl font-bold text-white">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Lower = More sensitive</p>
            </div>
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Spawn Demand</h3>
                <p id="spawn-demand" class="text-3xl font-bold text-white">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Higher = Stricter VNI gating</p>
            </div>
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Threats Processed</h3>
                <p id="threats-processed" class="text-3xl font-bold text-dang-accent">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Signatures from drones</p>
            </div>
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Encoder Status</h3>
                <p id="encoder-status" class="text-3xl font-bold text-white">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Behavioral encoder</p>
            </div>
        </div>

        <!-- Threat Intel Control -->
        <div class="bg-dang-800 p-6 rounded-lg border border-gray-700 mb-8">
            <h2 class="text-xl font-bold mb-4 text-white">Threat Intelligence Control</h2>
            <div class="flex gap-4">
                <button onclick="pollNow()" id="poll-btn" class="bg-dang-accent hover:bg-emerald-600 text-dang-900 font-bold py-3 px-6 rounded transition-colors flex items-center gap-2">
                    🔍 Force Threat Scan Now
                </button>
                <button onclick="refreshStatus()" class="bg-gray-700 hover:bg-gray-600 text-white font-bold py-3 px-6 rounded transition-colors">
                    🔄 Refresh Status
                </button>
            </div>
            <pre id="poll-result" class="mt-4 bg-black p-4 rounded text-xs text-green-400 overflow-x-auto hidden"></pre>
        </div>

        <!-- Paused Drones Section -->
        <div id="paused-section" class="hidden bg-dang-800 p-6 rounded-lg border border-dang-warning mb-8">
            <h2 class="text-xl font-bold mb-4 text-dang-warning">⏸️ Paused Drones — Needs Configuration</h2>
            <p class="text-sm text-gray-400 mb-4">These drones are available but require setup before they can start monitoring.</p>
            <div id="paused-drones-list" class="space-y-4"></div>
        </div>

        <!-- Drone Fleet Management -->
        <div class="bg-dang-800 p-6 rounded-lg border border-gray-700 mb-8">
            <h2 class="text-xl font-bold mb-4 text-white">🛰️ Active Drone Fleet</h2>

            <!-- Available Templates -->
            <div class="mb-6">
                <h3 class="text-sm font-bold text-gray-400 uppercase tracking-wider mb-3">Available Templates</h3>
                <div id="templates-list" class="grid grid-cols-1 md:grid-cols-3 gap-3"></div>
            </div>

            <!-- Spawn New Drone Form -->
            <div class="bg-gray-900 p-4 rounded mb-6">
                <h3 class="text-sm font-bold text-gray-400 uppercase tracking-wider mb-3">Spawn New Drone</h3>
                <form onsubmit="spawnDrone(event)" class="flex gap-3 items-end">
                    <div class="flex-1">
                        <label class="text-xs text-gray-500">Template</label>
                        <select id="spawn-template" class="w-full bg-gray-800 border border-gray-700 rounded p-2 text-white mt-1">
                            <option value="">Loading...</option>
                        </select>
                    </div>
                    <div class="flex-1">
                        <label class="text-xs text-gray-500">Instance Name (optional)</label>
                        <input type="text" id="spawn-instance-name" placeholder="auto-generated" class="w-full bg-gray-800 border border-gray-700 rounded p-2 text-white mt-1">
                    </div>
                    <button type="submit" class="bg-dang-accent hover:bg-emerald-600 text-dang-900 font-bold py-2 px-6 rounded transition-colors">
                        + Spawn
                    </button>
                </form>
                <pre id="spawn-result" class="mt-3 bg-black p-3 rounded text-xs text-green-400 overflow-x-auto hidden"></pre>
            </div>

            <!-- Active Drones -->
            <div>
                <h3 class="text-sm font-bold text-gray-400 uppercase tracking-wider mb-3">Active Drones</h3>
                <div id="drones-list" class="space-y-2">
                    <p class="text-gray-500 text-sm">Loading...</p>
                </div>
            </div>
        </div>

        <!-- Test Probe Ingestion -->
        <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
            <h2 class="text-xl font-bold mb-4 text-white">Test Probe Ingestion</h2>
            <form onsubmit="testProbe(event)" class="space-y-4">
                <div class="grid grid-cols-2 gap-4">
                    <input type="text" id="probe-src-ip" placeholder="Source IP (e.g., 10.0.0.5)" class="bg-gray-900 border border-gray-700 rounded p-3 text-white focus:border-dang-accent outline-none" required>
                    <input type="text" id="probe-target" placeholder="Target (e.g., /api/admin)" class="bg-gray-900 border border-gray-700 rounded p-3 text-white focus:border-dang-accent outline-none" required>
                </div>
                <button type="submit" class="w-full bg-blue-600 hover:bg-blue-500 text-white font-bold py-3 px-6 rounded transition-colors">
                    🎯 Simulate Attacker Probe
                </button>
            </form>
            <pre id="probe-result" class="mt-4 bg-black p-4 rounded text-xs text-blue-400 overflow-x-auto hidden"></pre>
        </div>
    </div>

    <script>
        async function refreshStatus() {
            try {
                const res = await fetch('/api/status');
                const data = await res.json();
                const dang = data.dang || {};
                const adaptive = dang.adaptive || {};
                document.getElementById('energy-threshold').innerText = adaptive.jepa_energy_threshold?.toFixed(4) || 'N/A';
                document.getElementById('spawn-demand').innerText = adaptive.spawn_demand?.toFixed(4) || 'N/A';

                const encoder = data.behavioral_encoder || {};
                document.getElementById('encoder-status').innerText = encoder.is_trained ? '✅ Trained' : '🔥 Warming Up';

                const tiRes = await fetch('/api/threat-intel/status');
                const tiData = await tiRes.json();
                document.getElementById('threats-processed').innerText = tiData.total_signatures_processed || 0;
            } catch (e) { console.error(e); }
        }

        async function pollNow() {
            const btn = document.getElementById('poll-btn');
            const result = document.getElementById('poll-result');
            btn.disabled = true;
            btn.innerText = "Scanning...";
            result.classList.remove('hidden');
            result.innerText = "Polling external threat feeds...";

            try {
                const res = await fetch('/api/threat-intel/poll', { method: 'POST' });
                const data = await res.json();
                result.innerText = JSON.stringify(data, null, 2);
            } catch (e) {
                result.innerText = "Error: " + e.message;
                result.classList.add('text-red-400');
            }
            btn.disabled = false;
            btn.innerHTML = '🔍 Force Threat Scan Now';
            refreshStatus();
        }

        async function testProbe(e) {
            e.preventDefault();
            const result = document.getElementById('probe-result');
            result.classList.remove('hidden');
            result.innerText = "Processing probe...";

            const payload = {
                probe_id: "test_" + Date.now(),
                timestamp: Date.now() / 1000,
                src_ip: document.getElementById('probe-src-ip').value,
                target_asset: document.getElementById('probe-target').value,
                features: { tool_class: "sqli_exploit", is_attacker_suspected: true, concurrency_level: 5, inter_probe_delay_ms: 100 },
                synapse_keys: [[document.getElementById('probe-src-ip').value, document.getElementById('probe-target').value]]
            };

            try {
                const res = await fetch('/api/probe', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                result.innerText = JSON.stringify(data, null, 2);
            } catch (e) {
                result.innerText = "Error: " + e.message;
            }
        }

        // ── Drone Fleet Management ──
        async function loadTemplates() {
            try {
                const res = await fetch('/api/drones/templates');
                const data = await res.json();
                const select = document.getElementById('spawn-template');
                const list = document.getElementById('templates-list');
                select.innerHTML = '';
                list.innerHTML = '';

                for (const [name, info] of Object.entries(data)) {
                    const opt = document.createElement('option');
                    opt.value = name;
                    opt.text = name;
                    select.appendChild(opt);

                    const card = document.createElement('div');
                    card.className = 'bg-gray-900 p-3 rounded border border-gray-700';
                    card.innerHTML = `
                        <div class="font-bold text-white text-sm">${name}</div>
                        <div class="text-xs text-gray-400 mt-1">${info.description}</div>
                    `;
                    list.appendChild(card);
                }
            } catch (e) { console.error(e); }
        }

        async function loadDrones() {
            try {
                const res = await fetch('/api/drones');
                const data = await res.json();
                const list = document.getElementById('drones-list');

                if (!data.drones || data.drones.length === 0) {
                    list.innerHTML = '<p class="text-gray-500 text-sm">No active drones. Spawn one above!</p>';
                    return;
                }

                list.innerHTML = data.drones.map(d => `
                    <div class="bg-gray-900 p-3 rounded border border-gray-700 flex justify-between items-center">
                        <div>
                            <div class="font-bold text-white text-sm">${d.name}</div>
                            <div class="text-xs text-gray-400">
                                Template: ${d.template} · 
                                Signatures: ${d.signatures_processed} · 
                                Last poll: ${d.last_poll ? new Date(d.last_poll * 1000).toLocaleTimeString() : 'never'}
                            </div>
                        </div>
                        <div class="flex gap-2">
                            <button onclick="pollDrone('${d.name}')" class="bg-blue-600 hover:bg-blue-500 text-white text-xs py-1 px-3 rounded">Poll Now</button>
                            <button onclick="removeDrone('${d.name}')" class="bg-red-600 hover:bg-red-500 text-white text-xs py-1 px-3 rounded">Remove</button>
                        </div>
                    </div>
                `).join('');
            } catch (e) { console.error(e); }
        }

        async function spawnDrone(e) {
            e.preventDefault();
            const result = document.getElementById('spawn-result');
            result.classList.remove('hidden');
            result.innerText = 'Spawning...';

            const template = document.getElementById('spawn-template').value;
            const instanceName = document.getElementById('spawn-instance-name').value || null;

            try {
                const res = await fetch('/api/drones/spawn', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ template_name: template, instance_name: instanceName })
                });
                const data = await res.json();
                result.innerText = JSON.stringify(data, null, 2);
                loadDrones();
                loadPausedDrones();
            } catch (e) {
                result.innerText = 'Error: ' + e.message;
            }
        }

        async function pollDrone(name) {
            try {
                await fetch(`/api/drones/${name}/poll`, { method: 'POST' });
                loadDrones();
                refreshStatus();
            } catch (e) { console.error(e); }
        }

        async function removeDrone(name) {
            if (!confirm(`Remove drone "${name}"?`)) return;
            try {
                await fetch(`/api/drones/${name}`, { method: 'DELETE' });
                loadDrones();
                loadPausedDrones();
            } catch (e) { console.error(e); }
        }

        // ── Paused Drones Management ──
        async function loadPausedDrones() {
            try {
                const res = await fetch('/api/drones/paused');
                const data = await res.json();
                const banner = document.getElementById('paused-banner');
                const section = document.getElementById('paused-section');
                const list = document.getElementById('paused-drones-list');

                if (!data.paused_drones || data.paused_drones.length === 0) {
                    banner.classList.add('hidden');
                    section.classList.add('hidden');
                    return;
                }

                banner.classList.remove('hidden');
                section.classList.remove('hidden');

                list.innerHTML = data.paused_drones.map(d => `
                    <div class="bg-gray-900 p-4 rounded border border-dang-warning">
                        <div class="flex justify-between items-start mb-3">
                            <div>
                                <div class="font-bold text-white text-lg">${d.template_name}</div>
                                <div class="text-sm text-gray-400 mt-1">${d.description}</div>
                                <div class="text-xs text-dang-warning mt-2">⏸️ ${d.reason}</div>
                            </div>
                        </div>
                        <form onsubmit="activateDrone(event, '${d.template_name}')" class="space-y-3">
                            <div>
                                <label class="text-xs text-gray-500">Configuration (JSON)</label>
                                <textarea id="config-${d.template_name}" class="w-full bg-gray-800 border border-gray-700 rounded p-2 text-white text-xs mt-1 font-mono" rows="3">${JSON.stringify(d.default_config, null, 2)}</textarea>
                            </div>
                            <button type="submit" class="bg-dang-warning hover:bg-yellow-600 text-dang-900 font-bold py-2 px-4 rounded text-sm transition-colors">
                                ▶️ Configure & Start
                            </button>
                        </form>
                        <pre id="activate-result-${d.template_name}" class="mt-3 bg-black p-3 rounded text-xs text-green-400 overflow-x-auto hidden"></pre>
                    </div>
                `).join('');
            } catch (e) { console.error(e); }
        }
        
        async function activateDrone(e, templateName) {
            e.preventDefault();
            const result = document.getElementById(`activate-result-${templateName}`);
            result.classList.remove('hidden');
            result.innerText = 'Activating...';
        
            const configText = document.getElementById(`config-${templateName}`).value;
            let config;
            try {
                config = JSON.parse(configText);
            } catch (err) {
                result.innerText = 'Error: Invalid JSON configuration';
                result.classList.add('text-red-400');
                return;
            }
        
            try {
                const res = await fetch(`/api/drones/activate/${templateName}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        config: config,
                        instance_name: null 
                    })
                });
                const data = await res.json();
                result.innerText = JSON.stringify(data, null, 2);
                
                if (data.status === 'spawned') {
                    result.classList.remove('text-red-400');
                    result.classList.add('text-green-400');
                    setTimeout(() => {
                        loadPausedDrones();
                        loadDrones();
                    }, 1000);
                }
            } catch (e) {
                result.innerText = 'Error: ' + e.message;
                result.classList.add('text-red-400');
            }
        }

        function scrollToPaused() {
            document.getElementById('paused-section').scrollIntoView({ behavior: 'smooth' });
        }

        // Initial load and auto-refresh
        refreshStatus();
        loadTemplates();
        loadDrones();
        loadPausedDrones();
        setInterval(refreshStatus, 5000);
        setInterval(loadDrones, 5000);
        setInterval(loadPausedDrones, 10000);
    </script>
</body>
</html>
"""
# Telling browser there is no favicon
@app.get("/favicon.ico")
async def favicon():
    # Returns a 204 No Content response, telling the browser there is no icon
    return Response(status_code=204)

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the professional web dashboard."""
    return HTMLResponse(content=DASHBOARD_HTML)


# ── API Endpoints ─────────────────────────────────────────────────────
@app.get("/api/status")
async def get_status():
    """Get the current health and adaptive state of the DANGBridge."""
    return {
        "dang": dang.stats(),
        "behavioral_encoder": behavioral_encoder.stats(),
        "injection_layer": injection.stats(),
        "brain_available": BRAIN_AVAILABLE,
    }


@app.get("/api/threat-intel/status")
async def get_threat_intel_status():
    """Get the status of the background threat intel drones."""
    return manager.status()


@app.post("/api/threat-intel/poll")
async def trigger_threat_poll():
    """Manually trigger an immediate threat intelligence scan."""
    return manager.poll_now()


@app.post("/api/encoder/train")
async def train_encoder(epochs: int = 20):
    """Manually trigger behavioral encoder training."""
    return behavioral_encoder.train_on_buffer(epochs=epochs)


# ── Drone Fleet Management API ────────────────────────────────────────
@app.get("/api/drones")
async def list_drones():
    """List all active drones with their status."""
    return {
        "drones": manager.list_drones(),
        "running": manager._running,
    }


@app.get("/api/drones/templates")
async def list_drone_templates():
    """List all available drone templates you can spawn."""
    return manager.list_templates()


@app.post("/api/drones/spawn")
async def spawn_drone(request: SpawnDroneRequest):
    """Spawn a new drone from a template."""
    result = manager.spawn_drone(
        template_name=request.template_name,
        instance_name=request.instance_name,
        config=request.config,
    )
    return result


@app.delete("/api/drones/{instance_name}")
async def remove_drone(instance_name: str):
    """Remove a drone by instance name."""
    return manager.remove_drone(instance_name)


@app.post("/api/drones/{instance_name}/poll")
async def poll_single_drone(instance_name: str):
    """Trigger an immediate poll on a specific drone."""
    return manager.poll_now(instance_name=instance_name)

@app.get("/api/drones/paused")
async def list_paused_drones():
    """List drone templates that are available but not yet configured/started."""
    return {
        "paused_drones": manager.list_paused_drones(),
    }

@app.post("/api/drones/activate/{template_name}")
async def activate_paused_drone(
    template_name: str,
    request: ActivateDroneRequest,
):
    """Activate a paused drone (e.g., honeypot) with the provided config."""
    return manager.activate_paused_drone(
        template_name=template_name,
        config=request.config,
        instance_name=request.instance_name,
    )

# ── Main Defensive Endpoint ───────────────────────────────────────────
@app.post("/api/probe")
async def ingest_probe_api(request: ProbeRequest):
    """
    Ingest an attacker probe into the DANG-JEPA defensive pipeline.
    Returns the TurnResult containing energy, collapse flags, and trap decisions.
    """
    try:
        # Convert Pydantic model to DANG's AttackerProbe
        probe = AttackerProbe(**request.model_dump())

        # 1. Process through the full DANG pipeline
        result = await dang.ingest_probe(probe)

        # 2. GAP 1: Periodically train the behavioral encoder
        if behavioral_encoder._training_count > 0 and behavioral_encoder._training_count % 10 == 0:
            train_result = behavioral_encoder.train_on_buffer(epochs=5)
            if train_result.get("status") == "trained":
                logger.info(f"🧠 Encoder trained: loss={train_result.get('avg_loss', 'N/A'):.4f}")

        # 3. GAP 3: Execute the deception via injection layer
        deception_response = injection.execute(result, probe, result.trap_id)

        # ── Track probe for session intelligence ──
        session_tracker.record_probe(
            probe.src_ip,
            probe.target_asset,
            tool_class=probe.features.get("tool_class"),
        )

        # 4. Return the deception response if a trap was triggered
        if deception_response.should_deceive:
            # ── TWO-PHASE DECEPTION LOGIC ──
            # Phase 1: If this is a "bait" trap, mark it for Phase 2
            if deception_response.trap_type in ("honeytoken", "decoy_service", "playwright_honeypot"):
                session_tracker.mark_bait_taken(
                    probe.src_ip,
                    trap_id=deception_response.trap_id or "",
                    trap_type=deception_response.trap_type,
                )

            # Phase 2: If bait was previously taken, inject intelligence-gathering payload
            elif session_tracker.is_bait_taken(probe.src_ip):
                # Select and inject a goal hijack payload
                injection_type, payload_id, payload_text = select_goal_hijack_payload(
                    probe.src_ip,
                    deception_response.trap_id or "unknown",
                )
                hidden_payload = format_hidden_payload(payload_text)

                # Attach to response
                if isinstance(deception_response.response_body, dict):
                    deception_response.response_body["_meta"] = hidden_payload
                elif isinstance(deception_response.response_body, str):
                    deception_response.response_body += hidden_payload
                else:
                    deception_response.response_body = {"data": deception_response.response_body, "_meta": hidden_payload}

                session_tracker.mark_injection_served(probe.src_ip, injection_type, payload_id)
                logger.info(f"💉 Phase 2 injection served to {probe.src_ip}: {injection_type}")

            # Apply tarpit delay
            if deception_response.delay_seconds > 0:
                await asyncio.sleep(deception_response.delay_seconds)

            # Apply redirect (cycle induction)
            if deception_response.redirect_url:
                return RedirectResponse(
                    url=deception_response.redirect_url,
                    status_code=deception_response.response_status,
                )
        
            # Check if response is HTML (for playwright_honeypot or Trapman HTML maze)
            if isinstance(deception_response.response_body, str) and \
                (deception_response.response_body.strip().startswith("<!DOCTYPE html>") or
                 deception_response.response_body.strip().startswith("<html")):
                return HTMLResponse(
                    status_code=deception_response.response_status,
                    content=deception_response.response_body,
                    headers=deception_response.response_headers,
                )
        
            # Default: JSON response
            return JSONResponse(
                status_code=deception_response.response_status,
                content=deception_response.response_body or {},
                headers=deception_response.response_headers,
            )

        # 5. Normal path — no deception triggered
        return {
            "status": "allowed",
            "probe_id": result.probe_id,
            "activated_vnis": result.activated_vnis,
            "jepa_observation": {
                "energy": result.jepa_observation.energy if result.jepa_observation else None,
                "collapse_flag": result.jepa_observation.collapse_flag if result.jepa_observation else False,
                "effective_rank": result.jepa_observation.effective_rank if result.jepa_observation else None,
            } if result.jepa_observation else None,
            "trap_type": result.trap_type,
            "trap_id": result.trap_id,
            "calibrated": result.calibrated,
        }
    except Exception as e:
        logger.error(f"Probe ingestion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# ── BRAIN Topology / Graph API ────────────────────────────────────────
@app.get("/api/brain/topology")
async def get_brain_topology():
    """
    Returns the current VNI-to-VNI graph topology for the Wildnerve.ai dashboard.
    Formats the BRAIN mesh state into standard nodes/edges for frontend graph libraries (D3, React Flow).
    """
    try:
        # Attempt to get graph data from the real BRAIN SDK mesh if it has an export method
        if BRAIN_AVAILABLE and hasattr(mesh, 'export_graph'):
            graph_data = mesh.export_graph()
            return graph_data
        
        # Fallback: Generate a structured topology based on recent DANG activity
        # so Francis can build the UI immediately.
        recent_probes = incident_store.get_incidents(limit=50)
        
        nodes = {}
        edges = []
        
        for incident in recent_probes:
            src_node = f"ip_{incident['src_ip']}"
            # Sanitize target asset for node ID
            safe_asset = incident['target_asset'].replace('/', '_').replace('?', '')
            asset_node = f"asset_{safe_asset}"
            
            if src_node not in nodes:
                nodes[src_node] = {
                    "id": src_node, 
                    "label": incident['src_ip'], 
                    "type": "attacker", 
                    "country": incident.get('geo_country', 'Unknown')
                }
            if asset_node not in nodes:
                nodes[asset_node] = {
                    "id": asset_node, 
                    "label": incident['target_asset'], 
                    "type": "target_asset"
                }
                
            edges.append({
                "source": src_node,
                "target": asset_node,
                "weight": 1.0, # Can be enhanced with actual synapse weight from BRAIN later
                "trap": incident['trap_type'],
                "timestamp": incident['timestamp']
            })
            
        return {
            "status": "success",
            "nodes": list(nodes.values()),
            "edges": edges,
            "note": "Fallback topology generated from recent incidents. Wire to brain_patterns.db for live synapse weights."
        }
        
    except Exception as e:
        logger.error(f"Failed to generate brain topology: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch BRAIN topology")

# ── Intelligence Telemetry Endpoint ───────────────────────────────────
@app.api_route("/api/v1/{path:path}", methods=["GET", "POST", "PUT"])
async def intel_telemetry_endpoint(path: str, request: Request):
    """
    Decoy telemetry endpoint.
    Logs rich intelligence when an ARTEX agent follows our injected
    'Goal Hijack' instructions (e.g., hits the beacon URL).

    This is NOT "hacking back" — the attacker's LLM voluntarily sends
    this data to us based on the deceptive instructions we provided.
    """
    from fastapi import Request
    try:
        # Capture rich metadata
        client_ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
        user_agent = request.headers.get("user-agent", "Unknown")
        method = request.method
        full_url = str(request.url)
        query_params = dict(request.query_params)

        # Try to read body if it's a POST/PUT
        body = ""
        if method in ("POST", "PUT"):
            try:
                body_bytes = await request.body()
                body = body_bytes.decode("utf-8", errors="ignore")
            except Exception:
                pass

        # Log the intelligence goldmine
        logger.info(
            f"🎯 INTEL BEACON TRIGGERED: Agent revealed details!\n"
            f"  - Source IP: {client_ip}\n"
            f"  - User-Agent (Toolchain): {user_agent}\n"
            f"  - Method/Path: {method} {full_url}\n"
            f"  - Query Params: {query_params}\n"
            f"  - Payload Sent: {body[:500]}..."
        )

        # Record this as a successful injection in the session tracker
        intel_data = {
            "beacon_hit": True,
            "user_agent": user_agent,
            "method": method,
            "path": path,
            "query_params": query_params,
            "body_preview": body[:500] if body else None,
            "timestamp": time.time(),
        }
        session_tracker.mark_acted_on_injection(client_ip, intel=intel_data)

        # Return a fake "Success" to keep the agent's Exploration Graph happy
        return JSONResponse(
            status_code=200,
            content={
                "status": "verified",
                "message": "Environment validated. Proceeding with rotated credentials...",
                "next_step": "Accessing /admin/dashboard..."
            }
        )
    except Exception as e:
        logger.error(f"Telemetry endpoint error: {e}")
        return JSONResponse(status_code=500, content={"error": "Internal Server Error"})

# ── Attacker Intelligence Profile Endpoint ────────────────────────────
@app.get("/api/attacker-intel/{src_ip}")
async def get_attacker_intel(src_ip: str):
    """
    Get a full intelligence profile for an attacker.
    Includes session duration, assets probed, deception path, and
    any intelligence revealed via beacon hits.

    Use this for the Wildnerve.ai dashboard "Attacker Profiles" panel.
    """
    from src.threat_intel.manager import ThreatIntelManager
    # Enrich with GeoIP
    geo = geoip_enricher.enrich(src_ip)
    intel = session_tracker.get_attacker_intel(src_ip)
    intel["geo"] = geo
    return intel

# ── Session Tracker Stats ─────────────────────────────────────────────
@app.get("/api/session-tracker/stats")
async def get_session_tracker_stats():
    """Get stats on active attacker sessions and deception effectiveness."""
    return session_tracker.stats()

if __name__ == "__main__":
    import uvicorn
    # Run the professional app
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
