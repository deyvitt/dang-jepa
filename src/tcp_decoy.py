# src/tcp_decoy.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
tcp_decoy.py — Protocol-aware TCP banner responder.
Spins up lightweight asyncio TCP listeners that immediately reply
with fake service banners (SSH, FTP, Telnet, SMTP, etc.) before
dropping the connection.

This is Option B in the ARTEX counter-strategy: it poisons the
attacker's Asset Graph by making nmap's -sV version detection
believe phantom services exist on decoy ports.

ARTEX's planner will then dispatch worker intents to "exploit this
SSH service," wasting massive amounts of time, tokens, and compute
on targets that don't exist.
"""
from __future__ import annotations
import asyncio
import logging
import random
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("tcp_decoy")


# ═══════════════════════════════════════════════════════════════════════
# BANNER CATALOGUE — realistic service fingerprints
# ═══════════════════════════════════════════════════════════════════════

BANNER_CATALOGUE: Dict[str, List[bytes]] = {
    "ssh": [
        b"SSH-2.0-OpenSSH_8.2p1 Ubuntu-4ubuntu0.5\r\n",
        b"SSH-2.0-OpenSSH_7.6p1 Ubuntu-4ubuntu0.5\r\n",
        b"SSH-2.0-OpenSSH_8.9p1 Ubuntu-3ubuntu0.1\r\n",
        b"SSH-2.0-dropbear_2022.82\r\n",
    ],
    "ftp": [
        b"220 (vsFTPd 3.0.3)\r\n",
        b"220 ProFTPD 1.3.5e Server ready.\r\n",
        b"220 Microsoft FTP Service\r\n",
    ],
    "telnet": [
        b"\xff\xfb\x01\xff\xfb\x03\xff\xfd\x03Debian GNU/Linux 10\r\nlogin: ",
        b"\xff\xfb\x01Ubuntu 20.04.3 LTS\r\nlogin: ",
    ],
    "smtp": [
        b"220 mail.example.com ESMTP Postfix (Ubuntu)\r\n",
        b"220 smtp.example.com ESMTP Sendmail 8.15.2\r\n",
    ],
    "mysql": [
        b"5.7.34-0ubuntu0.18.04.1\x00\x00\x00\x0a5.7.34\x00",
        b"8.0.27-0ubuntu0.20.04.1\x00\x00\x00\x0a8.0.27\x00",
    ],
    "redis": [
        b"-ERR wrong number of arguments for 'auth' command\r\n",
    ],
    "http": [
        b"HTTP/1.1 200 OK\r\nServer: Apache/2.4.41 (Ubuntu)\r\nContent-Type: text/html\r\n\r\n<html><body>Maintenance</body></html>",
        b"HTTP/1.1 200 OK\r\nServer: nginx/1.18.0 (Ubuntu)\r\nContent-Type: text/html\r\n\r\n<html><body>OK</body></html>",
    ],
}


# ═══════════════════════════════════════════════════════════════════════
# PORT → SERVICE MAPPING — what to pretend exists
# ═══════════════════════════════════════════════════════════════════════

DEFAULT_PORT_MAP: Dict[int, str] = {
    2222: "ssh",      # Alternative SSH port
    2223: "ssh",      # Another SSH decoy
    2121: "ftp",      # Alternative FTP port
    2323: "telnet",   # Alternative Telnet port
    2525: "smtp",     # Alternative SMTP port
    33060: "mysql",   # Alternative MySQL port
    63790: "redis",   # Alternative Redis port
    8080: "http",     # Alternative HTTP port
}


# ═══════════════════════════════════════════════════════════════════════
# TCP BANNER HANDLER
# ═══════════════════════════════════════════════════════════════════════

async def handle_tcp_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    service_type: str,
    hold_seconds: float = 2.0,
) -> None:
    """Handle a single TCP connection: send banner, hold, then drop.
    
    This mimics a real service just enough for nmap's -sV detection
    to log it as a "confirmed, versioned" service, but doesn't engage
    in any real protocol exchange. The attacker's tool burns a few
    seconds waiting for a response that never comes meaningfully.
    """
    peer = writer.get_extra_info("peername")
    peer_str = f"{peer[0]}:{peer[1]}" if peer else "unknown"
    
    banners = BANNER_CATALOGUE.get(service_type)
    if not banners:
        logger.warning(f"No banner for service_type={service_type}")
        writer.close()
        await writer.wait_closed()
        return
    
    # Pick a random banner variant (makes each scan look slightly different)
    banner = random.choice(banners)
    
    try:
        # Send the banner immediately
        writer.write(banner)
        await writer.drain()
        logger.info(
            f"🎣 TCP Decoy triggered: service={service_type} "
            f"banner={banner[:40]!r} peer={peer_str}"
        )
        
        # Hold the connection briefly to simulate a real service
        # This makes nmap wait and record the banner as "live"
        await asyncio.sleep(hold_seconds)
        
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        # Client disconnected — this is fine, nmap already got the banner
        logger.debug(f"TCP Decoy: client disconnected early peer={peer_str}")
    except Exception as e:
        logger.error(f"TCP Decoy error: {type(e).__name__}: {e}")
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════
# SERVER LAUNCHER
# ═══════════════════════════════════════════════════════════════════════

async def start_tcp_decoy_server(
    port: int,
    service_type: str,
    hold_seconds: float = 2.0,
) -> asyncio.Server:
    """Start a single TCP decoy server on the given port."""
    
    def _handler(reader, writer):
        return handle_tcp_connection(reader, writer, service_type, hold_seconds)
    
    server = await asyncio.start_server(_handler, "0.0.0.0", port)
    logger.info(f"✅ TCP Decoy listening on port {port} (service={service_type})")
    return server


async def start_all_tcp_decoys(
    port_map: Optional[Dict[int, str]] = None,
    hold_seconds: float = 2.0,
) -> List[asyncio.Server]:
    """Start all TCP decoy servers from the port map.
    
    Args:
        port_map: Dict of port -> service_type. Defaults to DEFAULT_PORT_MAP.
        hold_seconds: How long to hold each connection before dropping.
    
    Returns:
        List of asyncio.Server instances (for cleanup on shutdown).
    """
    port_map = port_map or DEFAULT_PORT_MAP
    servers = []
    
    for port, service_type in port_map.items():
        try:
            server = await start_tcp_decoy_server(port, service_type, hold_seconds)
            servers.append(server)
        except OSError as e:
            # Port already in use — skip silently (common in dev environments)
            logger.warning(
                f"⚠️ TCP Decoy could not bind port {port}: {e}. "
                f"Skipping (another service may be using it)."
            )
        except Exception as e:
            logger.error(f"TCP Decoy failed to start on port {port}: {e}")
    
    logger.info(f"🛡️ TCP Decoy Fleet: {len(servers)}/{len(port_map)} servers active")
    return servers


async def stop_all_tcp_decoys(servers: List[asyncio.Server]) -> None:
    """Gracefully shut down all TCP decoy servers."""
    for server in servers:
        try:
            server.close()
            await server.wait_closed()
        except Exception as e:
            logger.warning(f"TCP Decoy shutdown error: {e}")
    logger.info(f"🛑 TCP Decoy Fleet shut down ({len(servers)} servers)")
