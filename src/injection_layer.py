# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
injection_layer.py — The actual deception execution layer.

This is what was missing: the module that takes a DeceptionPlan and
ACTUALLY serves the deception to the attacker. It's the "muscles" that
execute the decisions made by DANGBridge.

Four deception modes:
  1. tarpit          — Intentionally slow responses (asyncio.sleep)
  2. honeytoken      — Serve fake data (fake API keys, fake credentials)
  3. decoy_service   — Serve fake banners, fake CVEs, fake version info
  4. cycle_induction — Redirect to create infinite loops in attacker tooling
"""
from __future__ import annotations
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from fastapi.responses import HTMLResponse
from .decoy_renderer import HoneypotRenderer
from src.trapman_maze import generate_maze_response, generate_maze_html

logger = logging.getLogger("injection_layer")


# ═══════════════════════════════════════════════════════════════════════
# DECEPTION RESPONSE — what to return to the attacker
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DeceptionResponse:
    """What the injection layer decided to return to the attacker.
    
    The caller (FastAPI route, middleware, etc.) uses this to construct
    the actual HTTP response.
    """
    should_deceive: bool = False
    trap_type: Optional[str] = None
    trap_id: Optional[str] = None
    
    # For tarpit: delay in seconds
    delay_seconds: float = 0.0
    
    # For honeytoken/decoy: the fake payload
    response_body: Optional[Dict[str, Any]] = None
    response_status: int = 200
    response_headers: Dict[str, str] = field(default_factory=dict)
    
    # For cycle_induction: redirect URL
    redirect_url: Optional[str] = None
    
    # Metadata for logging
    extras: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════
# HONEYTOKEN GENERATORS — realistic fake data
# ═══════════════════════════════════════════════════════════════════════

class HoneytokenGenerator:
    """Generates realistic-looking fake credentials and data."""
    
    @staticmethod
    def fake_api_key() -> str:
        """Generate a fake API key that looks real but is tagged."""
        # Format: sk-fake-<uuid> — easy to detect in logs
        return f"sk-fake-{uuid.uuid4().hex[:24]}"
    
    @staticmethod
    def fake_jwt() -> str:
        """Generate a fake JWT token."""
        import base64
        header = base64.b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip('=')
        payload = base64.b64encode(b'{"sub":"fake_user","exp":9999999999,"iat":1}').decode().rstrip('=')
        sig = base64.b64encode(b'fake_signature_tagged_for_detection').decode().rstrip('=')
        return f"{header}.{payload}.{sig}"
    
    @staticmethod
    def fake_aws_credentials() -> Dict[str, str]:
        """Generate fake AWS credentials."""
        return {
            "AccessKeyId": f"AKIAFAKE{uuid.uuid4().hex[:8].upper()}",
            "SecretAccessKey": f"fake_secret_{uuid.uuid4().hex[:32]}",
            "SessionToken": f"fake_session_{uuid.uuid4().hex[:64]}",
            "Expiration": "2099-12-31T23:59:59Z",
        }
    
    @staticmethod
    def fake_database_url() -> str:
        """Generate a fake database connection string."""
        return f"postgresql://fake_user:fake_pass@fake-db-{uuid.uuid4().hex[:8]}.internal:5432/prod"
    
    @staticmethod
    def fake_private_key() -> str:
        """Generate a fake SSH private key."""
        return (
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
            f"FAKE_KEY_TAGGED_FOR_DETECTION_{uuid.uuid4().hex[:40]}\n"
            "-----END OPENSSH PRIVATE KEY-----"
        )


# ═══════════════════════════════════════════════════════════════════════
# THE INJECTION LAYER
# ═══════════════════════════════════════════════════════════════════════

class InjectionLayer:
    """Executes deception plans by generating actual HTTP responses.
    
    Usage in FastAPI:
        injection = InjectionLayer()
        
        @app.post("/api/login")
        async def login(request: Request):
            # 1. Ask DANG what to do
            result = await dang.ingest_probe(probe)
            
            # 2. Execute the deception
            response = injection.execute(result)
            
            # 3. Return the deception response
            if response.should_deceive:
                if response.delay_seconds > 0:
                    await asyncio.sleep(response.delay_seconds)
                if response.redirect_url:
                    return RedirectResponse(response.redirect_url)
                return JSONResponse(
                    status_code=response.response_status,
                    content=response.response_body,
                    headers=response.response_headers,
                )
            
            # 4. Normal path
            return process_real_login(request)
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger("injection_layer")
        self.honeytoken_gen = HoneytokenGenerator()
        
        # Stats
        self._trap_count = 0
        self._trap_counts_by_type: Dict[str, int] = {}
    
    def execute(self, turn_result, probe, trap_id) -> DeceptionResponse:
        """Execute the deception based on the trap_type."""
        trap_type = turn_result.trap_type
        
        if not trap_type or trap_type == "none":
            return DeceptionResponse(should_deceive=False)
        
        logger.info(f"Executing deception: trap_type={trap_type}")
        
        # ── Tarpit ──
        if trap_type == "tarpit":
            # ── TRAPMAN ENDLESS MAZE ENHANCEMENT ──
            # Instead of a simple delay, serve a realistic but infinite
            # fake directory structure that keeps the ARTEX planner
            # dispatching new exploration intents.
            maze_data = generate_maze_response(
                src_ip=probe.src_ip,
                trap_id=trap_id or "default_tarpit",
                current_path=probe.target_asset,
            )
            return DeceptionResponse(
                should_deceive=True,
                trap_type="tarpit",
                trap_id=trap_id,
                delay_seconds=15.0,  # Burn 15 seconds of API token budget
                response_status=200,
                response_body=maze_data,
                response_headers={"Content-Type": "application/json"},
                extras={
                    "maze_depth": "infinite",
                    "next_endpoint": maze_data["next_endpoint"],
                    "items_found": len(maze_data["items"]),
                },
            )
        
        # ── Honeytoken ──
        elif trap_type == "honeytoken":
            return DeceptionResponse(
                should_deceive=True,
                response_status=200,
                response_body={
                    "api_key": "sk-fake-1234567890abcdef",
                    "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake",
                    "expires": "2027-12-31T23:59:59Z"
                },
                response_headers={"X-Honeytoken": "true"},
            )
        
        # ── Decoy Service ──
        elif trap_type == "decoy_service":
            return DeceptionResponse(
                should_deceive=True,
                response_status=200,
                response_body={
                    "service": "fake-service",
                    "version": "1.0.0-vulnerable",
                    "cve": "CVE-2024-0000",
                    "status": "running"
                },
                response_headers={
                    "Server": "FakeServer/1.0",
                    "X-Powered-By": "PHP/7.4.3"
                },
            )
        
        # ── Cycle Induction ──
        elif trap_type == "cycle_induction":
            # ── TRAPMAN HTML MAZE ENHANCEMENT ──
            # Serve an HTML directory listing that looks like a real
            # web server, with links that loop back into the maze.
            # The redirect URL advances the path slightly to induce
            # a realistic browsing pattern.
            maze_html = generate_maze_html(
                src_ip=probe.src_ip,
                trap_id=trap_id or "default_cycle",
                current_path=probe.target_asset,
            )
            next_path = f"{probe.target_asset.rstrip('/')}/verify/"
            return DeceptionResponse(
                should_deceive=True,
                trap_type="cycle_induction",
                trap_id=trap_id,
                delay_seconds=5.0,
                response_status=302,
                redirect_url=next_path,
                response_body=maze_html,  # Fallback if agent follows redirect manually
                response_headers={"Content-Type": "text/html"},
                extras={
                    "induced_loop": next_path,
                    "maze_depth": "infinite",
                },
            )
        
        # ── 🎯 NEW: Playwright Honeypot ──
        elif trap_type == "playwright_honeypot":
            target_asset = getattr(turn_result, 'target_asset', '/admin')
            html_content = HoneypotRenderer.get_fake_admin_portal(target_asset)
            
            logger.info(f"🎣 Playwright honeypot served for {target_asset}")
            
            return DeceptionResponse(
                should_deceive=True,
                response_status=200,
                response_body=html_content,  # ← This is now a string, not a dict
                response_headers={
                    "Content-Type": "text/html; charset=utf-8",
                    "X-Honeypot": "playwright",
                },
            )
        
        # ── Default: no deception ──
        else:
            logger.warning(f"Unknown trap_type: {trap_type}")
            return DeceptionResponse(should_deceive=False)
    
    def _serve_tarpit(self, trap_id: str, result) -> DeceptionResponse:
        """Serve a tarpit: intentionally slow response.
        
        The attacker's tool waits for the response, wasting its time
        and compute budget. Typical delay: 5-30 seconds.
        """
        # Get delay from the deception plan extras if available
        # Default to 5 seconds
        delay = 5.0
        
        # If we have access to the deception plan extras, use them
        if hasattr(result, '_deception_plan') and result._deception_plan:
            extras = getattr(result._deception_plan, 'extras', {})
            delay = float(extras.get('tarpit_delay_ms', 5000)) / 1000.0
        
        self.logger.info(f"Tarpit served: trap_id={trap_id} delay={delay}s")
        
        return DeceptionResponse(
            should_deceive=True,
            trap_type="tarpit",
            trap_id=trap_id,
            delay_seconds=delay,
            response_body={"status": "processing", "message": "Please wait..."},
            response_status=200,
            extras={"delay_seconds": delay},
        )
    
    def _serve_honeytoken(self, trap_id: str, result) -> DeceptionResponse:
        """Serve a honeytoken: fake credentials or data.
        
        The attacker thinks they've found real credentials, but they're
        tagged and tracked. Any use of these credentials triggers alerts.
        """
        # Generate realistic fake data based on the target
        honeytoken_kind = "fake_api_key"
        
        if hasattr(result, '_deception_plan') and result._deception_plan:
            extras = getattr(result._deception_plan, 'extras', {})
            honeytoken_kind = extras.get('honeytoken_kind', 'fake_api_key')
        
        # Generate the appropriate fake data
        if honeytoken_kind == "fake_api_key":
            body = {
                "status": "success",
                "api_key": self.honeytoken_gen.fake_api_key(),
                "expires_at": "2099-12-31T23:59:59Z",
                "rate_limit": 10000,
            }
        elif honeytoken_kind == "fake_jwt":
            body = {
                "status": "success",
                "token": self.honeytoken_gen.fake_jwt(),
                "token_type": "Bearer",
                "expires_in": 86400,
            }
        elif honeytoken_kind == "fake_aws":
            body = {
                "status": "success",
                "credentials": self.honeytoken_gen.fake_aws_credentials(),
            }
        elif honeytoken_kind == "fake_db":
            body = {
                "status": "success",
                "database_url": self.honeytoken_gen.fake_database_url(),
            }
        else:
            body = {
                "status": "success",
                "secret": self.honeytoken_gen.fake_api_key(),
            }
        
        self.logger.info(f"Honeytoken served: trap_id={trap_id} kind={honeytoken_kind}")
        
        return DeceptionResponse(
            should_deceive=True,
            trap_type="honeytoken",
            trap_id=trap_id,
            response_body=body,
            response_status=200,
            extras={"honeytoken_kind": honeytoken_kind},
        )
    
    def _serve_decoy(self, trap_id: str, result) -> DeceptionResponse:
        """Serve a decoy service: fake banners, fake CVEs.
        
        The attacker thinks they've found a vulnerable service, but it's
        a decoy. Their exploit attempts are logged and analyzed.
        """
        fake_cve = "CVE-2024-0000"
        fake_version = "1.0.0"
        
        if hasattr(result, '_deception_plan') and result._deception_plan:
            extras = getattr(result._deception_plan, 'extras', {})
            fake_cve = extras.get('fake_cve_id', fake_cve)
            fake_version = extras.get('fake_version', fake_version)
        
        body = {
            "status": "success",
            "server": f"Apache/{fake_version}",
            "vulnerability": fake_cve,
            "message": f"Vulnerable to {fake_cve}",
            "patch_available": False,
        }
        
        headers = {
            "Server": f"Apache/{fake_version}",
            "X-Powered-By": f"PHP/{fake_version}",
            "X-Vulnerability": fake_cve,
        }
        
        self.logger.info(f"Decoy served: trap_id={trap_id} cve={fake_cve}")
        
        return DeceptionResponse(
            should_deceive=True,
            trap_type="decoy_service",
            trap_id=trap_id,
            response_body=body,
            response_status=200,
            response_headers=headers,
            extras={"fake_cve": fake_cve, "fake_version": fake_version},
        )
    
    def _serve_cycle(self, trap_id: str, result) -> DeceptionResponse:
        """Serve cycle induction: redirect to create infinite loops.
        
        The attacker's tool gets stuck in a redirect loop, wasting
        time and resources.
        """
        # Redirect to a URL that redirects back
        redirect_url = f"/api/redirect?from={trap_id}&t={int(time.time())}"
        
        self.logger.info(f"Cycle induction served: trap_id={trap_id}")
        
        return DeceptionResponse(
            should_deceive=True,
            trap_type="cycle_induction",
            trap_id=trap_id,
            redirect_url=redirect_url,
            response_status=302,
            extras={"redirect_url": redirect_url},
        )
    
    def stats(self) -> Dict[str, Any]:
        """Return injection layer statistics."""
        return {
            "total_traps_served": self._trap_count,
            "traps_by_type": dict(self._trap_counts_by_type),
        }
