# src/reporting_api.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
reporting_api.py — FastAPI router for the Wildnerve dashboard.
Exposes all endpoints the partner's backend needs:
  - GET  /api/reports              — list blocked attacks (paginated)
  - GET  /api/reports/{report_id}  — single incident detail
  - GET  /api/metrics/summary      — dashboard KPIs
  - GET  /api/metrics/by-country   — GeoIP breakdown
  - GET  /api/metrics/by-trap      — trap type breakdown
  - GET  /api/vulnerabilities      — CVEs discovered by drones
  - POST /api/webhooks             — register a webhook
  - GET  /api/webhooks             — list webhooks
  - DELETE /api/webhooks/{id}      — remove a webhook
"""
from __future__ import annotations
import logging
import time
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

logger = logging.getLogger("reporting_api")

router = APIRouter(prefix="/api", tags=["reporting"])


# ═══════════════════════════════════════════════════════════════════════
# Pydantic Schemas (for OpenAPI docs)
# ═══════════════════════════════════════════════════════════════════════

class WebhookCreateRequest(BaseModel):
    url: str = Field(..., description="URL to receive POST events")
    secret: Optional[str] = Field(None, description="Shared secret for signature verification")
    events: list = Field(default=["incident.created"], description="Event types to subscribe to")


# ═══════════════════════════════════════════════════════════════════════
# INCIDENTS / REPORTS
# ═══════════════════════════════════════════════════════════════════════

@router.get("/reports")
async def list_reports(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    trap_type: Optional[str] = None,
    country: Optional[str] = None,
    severity: Optional[str] = None,
    since_hours: Optional[int] = Query(None, description="Only incidents from last N hours"),
):
    """
    List blocked attack incidents with optional filters.
    Use this for the dashboard's "Recent Attacks" table.
    """
    from app import incident_store
    min_ts = (time.time() - since_hours * 3600) if since_hours else None
    incidents = incident_store.get_incidents(
        limit=limit, offset=offset,
        trap_type=trap_type, country=country,
        min_timestamp=min_ts, severity=severity,
    )
    return {
        "count": len(incidents),
        "offset": offset,
        "incidents": incidents,
    }


@router.get("/reports/{report_id}")
async def get_report(report_id: str):
    """
    Get full details of a single incident.
    Use this for the "View Report" modal on the dashboard.
    """
    from app import incident_store
    incident = incident_store.get_incident(report_id)
    if not incident:
        raise HTTPException(status_code=404, detail="Report not found")
    return incident


@router.patch("/reports/{report_id}/status")
async def update_report_status(report_id: str, status: str = Query(...)):
    """Mark a report as reviewed/submitted."""
    from app import incident_store
    if status not in ("pending", "reviewed", "submitted"):
        raise HTTPException(status_code=400, detail="Invalid status")
    ok = incident_store.update_report_status(report_id, status)
    if not ok:
        raise HTTPException(status_code=404, detail="Report not found")
    return {"report_id": report_id, "status": status}


# ═══════════════════════════════════════════════════════════════════════
# METRICS / KPIs
# ═══════════════════════════════════════════════════════════════════════

@router.get("/metrics/summary")
async def metrics_summary(since_hours: int = Query(24, ge=1, le=720)):
    """
    Dashboard KPIs: total blocked, unique IPs, breakdowns.
    Poll this every 30-60 seconds for live updates.
    """
    from app import incident_store, injection
    since = time.time() - since_hours * 3600
    store_summary = incident_store.get_summary(since_timestamp=since)
    injection_stats = injection.stats()
    return {
        "period": {
            "hours": since_hours,
            "since_timestamp": since,
        },
        "total_incidents": store_summary["total_incidents"],
        "unique_attacker_ips": store_summary["unique_attacker_ips"],
        "by_trap_type": store_summary["by_trap_type"],
        "by_country": store_summary["by_country"],
        "by_severity": store_summary["by_severity"],
        "injection_layer": {
            "total_traps_served": injection_stats.get("total_traps_served", 0),
            "traps_by_type": injection_stats.get("traps_by_type", {}),
        },
    }


@router.get("/metrics/by-country")
async def metrics_by_country(since_hours: int = Query(24, ge=1, le=720)):
    """GeoIP breakdown — use for the world map visualization."""
    from app import incident_store
    since = time.time() - since_hours * 3600
    summary = incident_store.get_summary(since_timestamp=since)
    return {"by_country": summary["by_country"]}


@router.get("/metrics/by-trap")
async def metrics_by_trap(since_hours: int = Query(24, ge=1, le=720)):
    """Trap type breakdown — use for the pie chart."""
    from app import incident_store
    since = time.time() - since_hours * 3600
    summary = incident_store.get_summary(since_timestamp=since)
    return {"by_trap_type": summary["by_trap_type"]}


# ═══════════════════════════════════════════════════════════════════════
# VULNERABILITIES (from drones)
# ═══════════════════════════════════════════════════════════════════════

@router.get("/vulnerabilities")
async def list_vulnerabilities(limit: int = Query(50, ge=1, le=200)):
    """
    CVEs and vulnerabilities discovered by the 10 drones.
    Each entry includes the pre-warmed trap DANG will deploy.
    """
    from app import manager
    status = manager.status()
    vulns = []
    for drone in status.get("drones", []):
        for sig in drone.get("recent_signatures", []):
            meta = sig.get("metadata", {})
            vulns.append({
                "drone": drone.get("name"),
                "cve_id": meta.get("cve_id"),
                "title": meta.get("title"),
                "description": meta.get("description"),
                "product": meta.get("product"),
                "severity": sig.get("severity"),
                "trap_details": meta.get("trap_details"),
                "pub_date": meta.get("pub_date"),
                "link": meta.get("link"),
            })
    # Sort by severity, then truncate
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    vulns.sort(key=lambda v: severity_order.get(v.get("severity", "medium"), 2))
    return {"count": len(vulns[:limit]), "vulnerabilities": vulns[:limit]}


# ═══════════════════════════════════════════════════════════════════════
# WEBHOOKS
# ═══════════════════════════════════════════════════════════════════════

@router.post("/webhooks")
async def create_webhook(request: WebhookCreateRequest):
    """Register a webhook to receive real-time incident events."""
    from app import webhook_manager
    return webhook_manager.register(
        url=request.url, secret=request.secret, events=request.events,
    )


@router.get("/webhooks")
async def list_webhooks():
    """List all registered webhooks."""
    from app import webhook_manager
    return {"webhooks": webhook_manager.list_webhooks()}


@router.delete("/webhooks/{webhook_id}")
async def delete_webhook(webhook_id: int):
    """Remove a webhook subscription."""
    from app import webhook_manager
    ok = webhook_manager.unregister(webhook_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Webhook not found")
    return {"deleted": webhook_id}
