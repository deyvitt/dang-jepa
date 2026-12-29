# app.py
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

# DANG-JEPA Imports
from dangbridge import DANGBridge
from src.brain_interface import MockMesh
from src.parser import AttackerProbe
from src.threat_intel.manager import ThreatIntelManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("dang_app")

# ── Global State ──────────────────────────────────────────────────────
# Use a shared state directory so the app and threat intel share learned thresholds
STATE_DIR = "./dang_state"

# Initialize the core defensive bridge (uses MockMesh if BRAIN SDK is not installed)
dang = DANGBridge(mesh=MockMesh(), state_dir=STATE_DIR)

# Initialize the Threat Intel Manager (runs in a background thread)
manager = ThreatIntelManager(bridge=dang, poll_interval_seconds=60)
manager.register_default_drones()


# ── Lifespan Management ───────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background services on boot, clean up on shutdown."""
    logger.info("🚀 Starting DANG-JEPA Defensive System...")
    manager.start()
    logger.info("✅ Threat Intel drones are now patrolling in the background.")
    yield
    logger.info("🛑 Shutting down DANG-JEPA...")
    manager.stop()
    logger.info("✅ Clean shutdown complete.")


app = FastAPI(
    title="DANG-JEPA Defense API",
    description="Decentralized ARTEX Nullifier Guard — Behavioral Prediction & Deception",
    version="1.0.0",
    lifespan=lifespan,
)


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
        tailwind.config = { theme: { extend: { colors: { dang: { 900: '#0f172a', 800: '#1e293b', accent: '#10b981', danger: '#ef4444' } } } } }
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
                <p class="text-gray-400 text-sm mt-1">Decentralized ARTEX Nullifier Guard — Command Center</p>
            </div>
            <div class="flex items-center gap-2">
                <span class="w-3 h-3 bg-dang-accent rounded-full pulse"></span>
                <span class="text-dang-accent text-sm font-bold">SYSTEM ONLINE</span>
            </div>
        </header>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Energy Threshold</h3>
                <p id="energy-threshold" class="text-3xl font-bold text-white">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Lower = More sensitive to anomalies</p>
            </div>
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Spawn Demand</h3>
                <p id="spawn-demand" class="text-3xl font-bold text-white">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Higher = Stricter VNI diversity gating</p>
            </div>
            <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
                <h3 class="text-gray-400 text-xs uppercase tracking-wider mb-2">Threats Processed</h3>
                <p id="threats-processed" class="text-3xl font-bold text-dang-accent">Loading...</p>
                <p class="text-xs text-gray-500 mt-2">Total signatures ingested from drones</p>
            </div</div>

        <div class="bg-dang-800 p-6 rounded-lg border border-gray-700 mb-8">
            <h2 class="text-xl font-bold mb-4 text-white">Threat Intelligence Control</h2>
            <div class="flex gap-4">
                <button onclick="pollNow()" id="poll-btn" class="bg-dang-accent hover:bg-emerald-600 text-dang-900 font-bold py-3 px-6 rounded transition-colors flex items-center gap-2">
                    <svg xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" /></svg>
                    Force Threat Scan Now
                </button>
                <button onclick="refreshStatus()" class="bg-gray-700 hover:bg-gray-600 text-white font-bold py-3 px-6 rounded transition-colors">
                    Refresh Status
                </button>
            </div>
            <pre id="poll-result" class="mt-4 bg-black p-4 rounded text-xs text-green-400 overflow-x-auto hidden"></pre>
        </div>

        <div class="bg-dang-800 p-6 rounded-lg border border-gray-700">
            <h2 class="text-xl font-bold mb-4 text-white">Test Probe Ingestion</h2>
            <form onsubmit="testProbe(event)" class="space-y-4">
                <div class="grid grid-cols-2 gap-4">
                    <input type="text" id="probe-src-ip" placeholder="Source IP (e.g., 10.0.0.5)" class="bg-gray-900 border border-gray-700 rounded p-3 text-white focus:border-dang-accent outline-none" required>
                    <input type="text" id="probe-target" placeholder="Target (e.g., /api/admin)" class="bg-gray-900 border border-gray-700 rounded p-3 text-white focus:border-dang-accent outline-none" required>
                </div>
                <button type="submit" class="w-full bg-blue-600 hover:bg-blue-500 text-white font-bold py-3 px-6 rounded transition-colors">
                    Simulate Attacker Probe
                </button>
            </form>
            <pre id="probe-result" class="mt-4 bg-black p-4 rounded text-xs text-blue-400 overflow-x-auto hidden"></pre this is a placeholder></pre>
        </div>
    </div>

    <script>
        async function refreshStatus() {
            try {
                const res = await fetch('/api/status');
                const data = await res.json();
                document.getElementById('energy-threshold').innerText = data.adaptive.jepa_energy_threshold?.toFixed(4) || 'N/A';
                document.getElementById('spawn-demand').innerText = data.adaptive.spawn_demand?.toFixed(4) || 'N/A';
                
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
            btn.innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" /></svg> Force Threat Scan Now';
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
                features: { tool_class: "dir_enum", is_attacker_suspected: true, concurrency_level: 5 },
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

        // Initial load and auto-refresh every 5 seconds
        refreshStatus();
        setInterval(refreshStatus, 5000);
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the professional web dashboard."""
    return HTMLResponse(content=DASHBOARD_HTML)


# ── API Endpoints ─────────────────────────────────────────────────────
@app.get("/api/status")
async def get_status():
    """Get the current health and adaptive state of the DANGBridge."""
    return dang.stats()


@app.get("/api/threat-intel/status")
async def get_threat_intel_status():
    """Get the status of the background threat intel drones."""
    return manager.status()


@app.post("/api/threat-intel/poll")
async def trigger_threat_poll():
    """Manually trigger an immediate threat intelligence scan."""
    return manager.poll_now()


@app.post("/api/probe")
async def ingest_probe_api(request: ProbeRequest):
    """
    Ingest an attacker probe into the DANG-JEPA defensive pipeline.
    Returns the TurnResult containing energy, collapse flags, and trap decisions.
    """
    try:
        # Convert Pydantic model to DANG's AttackerProbe
        probe = AttackerProbe(**request.model_dump())
        
        # Process through the full DANG pipeline
        result = await dang.ingest_probe(probe)
        
        return {
            "status": "success",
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


if __name__ == "__main__":
    import uvicorn
    # Run the professional app
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
