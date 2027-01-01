# src/incident_store.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
incident_store.py — Persistent storage for blocked attack incidents.
Captures every deception served by the InjectionLayer, enriches it
with GeoIP data, and stores it in SQLite for the Wildnerve dashboard
to consume via the Reporting API.
"""
from __future__ import annotations
import sqlite3
import json
import logging
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
from pathlib import Path

logger = logging.getLogger("incident_store")


@dataclass
class Incident:
    """A single blocked attack incident, ready for the dashboard."""
    report_id: str
    timestamp: float
    probe_id: str
    src_ip: str
    target_asset: str
    trap_type: str
    trap_id: str
    trap_details: Dict[str, Any]
    # GeoIP enrichment
    geo_country: str = "Unknown"
    geo_city: str = "Unknown"
    geo_asn: str = "Unknown"
    isp_name: str = "Unknown"
    # Vulnerability context (if drone-mapped)
    cve_id: Optional[str] = None
    vulnerability_title: Optional[str] = None
    severity: str = "medium"
    # Raw evidence
    raw_payload: Optional[Dict[str, Any]] = None
    user_agent: Optional[str] = None
    tool_class: Optional[str] = None
    # Reporting state
    report_status: str = "pending"  # pending | reviewed | submitted
    created_at: float = 0.0


class IncidentStore:
    """SQLite-backed store for blocked attack incidents."""

    def __init__(self, db_path: str = "./dang_state/incidents.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info(f"IncidentStore initialized at {db_path}")

    def _init_db(self) -> None:
        """Create the incidents table if it doesn't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    report_id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    probe_id TEXT NOT NULL,
                    src_ip TEXT NOT NULL,
                    target_asset TEXT NOT NULL,
                    trap_type TEXT NOT NULL,
                    trap_id TEXT NOT NULL,
                    trap_details TEXT,
                    geo_country TEXT,
                    geo_city TEXT,
                    geo_asn TEXT,
                    isp_name TEXT,
                    cve_id TEXT,
                    vulnerability_title TEXT,
                    severity TEXT,
                    raw_payload TEXT,
                    user_agent TEXT,
                    tool_class TEXT,
                    report_status TEXT DEFAULT 'pending',
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_timestamp
                ON incidents(timestamp DESC)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_src_ip
                ON incidents(src_ip)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_trap_type
                ON incidents(trap_type)
            """)
            conn.commit()

    def record_incident(self, incident: Incident) -> None:
        """Persist a new incident."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO incidents (
                    report_id, timestamp, probe_id, src_ip, target_asset,
                    trap_type, trap_id, trap_details,
                    geo_country, geo_city, geo_asn, isp_name,
                    cve_id, vulnerability_title, severity,
                    raw_payload, user_agent, tool_class,
                    report_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                incident.report_id,
                incident.timestamp,
                incident.probe_id,
                incident.src_ip,
                incident.target_asset,
                incident.trap_type,
                incident.trap_id,
                json.dumps(incident.trap_details),
                incident.geo_country,
                incident.geo_city,
                incident.geo_asn,
                incident.isp_name,
                incident.cve_id,
                incident.vulnerability_title,
                incident.severity,
                json.dumps(incident.raw_payload) if incident.raw_payload else None,
                incident.user_agent,
                incident.tool_class,
                incident.report_status,
                incident.created_at or time.time(),
            ))
            conn.commit()
        logger.info(
            f"Incident recorded: report_id={incident.report_id} "
            f"src_ip={incident.src_ip} trap={incident.trap_type} "
            f"country={incident.geo_country}"
        )

    def get_incidents(
        self,
        limit: int = 50,
        offset: int = 0,
        trap_type: Optional[str] = None,
        country: Optional[str] = None,
        min_timestamp: Optional[float] = None,
        severity: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query incidents with optional filters."""
        query = "SELECT * FROM incidents WHERE 1=1"
        params: List[Any] = []

        if trap_type:
            query += " AND trap_type = ?"
            params.append(trap_type)
        if country:
            query += " AND geo_country = ?"
            params.append(country)
        if min_timestamp:
            query += " AND timestamp >= ?"
            params.append(min_timestamp)
        if severity:
            query += " AND severity = ?"
            params.append(severity)

        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def get_incident(self, report_id: str) -> Optional[Dict[str, Any]]:
        """Get a single incident by report_id."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM incidents WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_summary(self, since_timestamp: Optional[float] = None) -> Dict[str, Any]:
        """Get dashboard KPI summary."""
        since = since_timestamp or (time.time() - 86400)  # Last 24h default
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM incidents WHERE timestamp >= ?",
                (since,),
            ).fetchone()[0]

            by_trap = conn.execute("""
                SELECT trap_type, COUNT(*) as count
                FROM incidents WHERE timestamp >= ?
                GROUP BY trap_type ORDER BY count DESC
            """, (since,)).fetchall()

            by_country = conn.execute("""
                SELECT geo_country, COUNT(*) as count
                FROM incidents WHERE timestamp >= ?
                GROUP BY geo_country ORDER BY count DESC LIMIT 20
            """, (since,)).fetchall()

            by_severity = conn.execute("""
                SELECT severity, COUNT(*) as count
                FROM incidents WHERE timestamp >= ?
                GROUP BY severity
            """, (since,)).fetchall()

            unique_ips = conn.execute(
                "SELECT COUNT(DISTINCT src_ip) FROM incidents WHERE timestamp >= ?",
                (since,),
            ).fetchone()[0]

        return {
            "period_seconds": time.time() - since,
            "total_incidents": total,
            "unique_attacker_ips": unique_ips,
            "by_trap_type": {row[0]: row[1] for row in by_trap},
            "by_country": {row[0]: row[1] for row in by_country},
            "by_severity": {row[0]: row[1] for row in by_severity},
        }

    def update_report_status(self, report_id: str, status: str) -> bool:
        """Mark a report as reviewed/submitted."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE incidents SET report_status = ? WHERE report_id = ?",
                (status, report_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def _row_to_dict(self, row) -> Dict[str, Any]:
        """Convert a SQLite row to a clean dict."""
        if row is None:
            return {}
        d = dict(row)
        # Parse JSON fields
        for key in ("trap_details", "raw_payload"):
            if d.get(key):
                try:
                    d[key] = json.loads(d[key])
                except (json.JSONDecodeError, TypeError):
                    d[key] = {}
        return d


# ═══════════════════════════════════════════════════════════════════════
# GeoIP Enrichment (Free tier, no API key required)
# ═══════════════════════════════════════════════════════════════════════

class GeoIPEnricher:
    """Enriches IPs with country/city/ASN data using ip-api.com."""

    def __init__(self, timeout: float = 2.0):
        self.timeout = timeout
        self._cache: Dict[str, Dict[str, str]] = {}

    def enrich(self, ip: str) -> Dict[str, str]:
        """Return GeoIP data for an IP. Cached in-memory."""
        if not ip or ip in ("127.0.0.1", "::1", "localhost"):
            return {"country": "Local", "city": "Local", "asn": "Local", "isp": "Local"}

        if ip in self._cache:
            return self._cache[ip]

        try:
            url = f"http://ip-api.com/json/{ip}?fields=country,city,as,isp,status"
            req = urllib.request.Request(url, headers={"User-Agent": "DANG-JEPA/2.0"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "success":
                    result = {
                        "country": data.get("country", "Unknown"),
                        "city": data.get("city", "Unknown"),
                        "asn": data.get("as", "Unknown"),
                        "isp": data.get("isp", "Unknown"),
                    }
                    self._cache[ip] = result
                    return result
        except Exception as e:
            logger.debug(f"GeoIP enrichment failed for {ip}: {e}")

        return {"country": "Unknown", "city": "Unknown", "asn": "Unknown", "isp": "Unknown"}
