# src/webhook_manager.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
webhook_manager.py — Real-time event push to subscriber endpoints.
When a new incident is recorded, this manager fires an HTTP POST to
all registered webhook URLs (e.g., Wildnerve.ai backend).
"""
from __future__ import annotations
import json
import logging
import sqlite3
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("webhook_manager")


class WebhookManager:
    """Manages webhook subscriptions and dispatches events."""

    def __init__(self, db_path: str = "./dang_state/webhooks.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._dispatch_threads: List[threading.Thread] = []
        logger.info(f"WebhookManager initialized at {db_path}")

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS webhooks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL UNIQUE,
                    secret TEXT,
                    events TEXT,
                    enabled INTEGER DEFAULT 1,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS webhook_deliveries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    webhook_id INTEGER,
                    event_type TEXT,
                    payload TEXT,
                    status TEXT,
                    attempts INTEGER DEFAULT 1,
                    last_attempt REAL,
                    response_code INTEGER,
                    FOREIGN KEY (webhook_id) REFERENCES webhooks(id)
                )
            """)
            conn.commit()

    def register(self, url: str, secret: Optional[str] = None,
                 events: Optional[List[str]] = None) -> Dict[str, Any]:
        """Register a new webhook subscriber."""
        events_json = json.dumps(events or ["incident.created"])
        created_at = time.time()
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO webhooks (url, secret, events, created_at)
                    VALUES (?, ?, ?, ?)
                """, (url, secret, events_json, created_at))
                conn.commit()
                webhook_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            logger.info(f"Webhook registered: id={webhook_id} url={url}")
            return {"id": webhook_id, "url": url, "status": "active"}
        except sqlite3.IntegrityError:
            return {"error": "Webhook URL already registered"}

    def unregister(self, webhook_id: int) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM webhooks WHERE id = ?", (webhook_id,))
            conn.commit()
            return cursor.rowcount > 0

    def list_webhooks(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM webhooks").fetchall()
        return [dict(r) for r in rows]

    def dispatch(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Fire the event to all registered webhooks (async, non-blocking)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            webhooks = conn.execute(
                "SELECT * FROM webhooks WHERE enabled = 1"
            ).fetchall()

        if not webhooks:
            return

        payload_json = json.dumps(payload)
        for wh in webhooks:
            events = json.loads(wh["events"] or "[]")
            if event_type not in events and "*" not in events:
                continue
            # Fire in a background thread so we don't block the probe pipeline
            t = threading.Thread(
                target=self._deliver,
                args=(wh["id"], wh["url"], wh["secret"], event_type, payload_json),
                daemon=True,
            )
            t.start()
            self._dispatch_threads.append(t)

    def _deliver(self, webhook_id: int, url: str, secret: Optional[str],
                 event_type: str, payload_json: str, max_attempts: int = 3) -> None:
        """Deliver a webhook with retry logic."""
        headers = {
            "Content-Type": "application/json",
            "X-DANG-Event": event_type,
            "User-Agent": "DANG-JEPA-Webhook/2.0",
        }
        if secret:
            headers["X-DANG-Signature"] = secret  # Simplified; use HMAC in prod

        for attempt in range(1, max_attempts + 1):
            try:
                req = urllib.request.Request(
                    url, data=payload_json.encode("utf-8"),
                    headers=headers, method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    status_code = resp.status
                    self._log_delivery(webhook_id, event_type, payload_json,
                                       "delivered", attempt, status_code)
                    logger.info(f"Webhook delivered: id={webhook_id} url={url} status={status_code}")
                    return
            except Exception as e:
                logger.warning(f"Webhook delivery failed: id={webhook_id} attempt={attempt} error={e}")
                if attempt < max_attempts:
                    time.sleep(2 ** attempt)  # Exponential backoff

        self._log_delivery(webhook_id, event_type, payload_json, "failed", max_attempts, 0)

    def _log_delivery(self, webhook_id: int, event_type: str, payload: str,
                      status: str, attempts: int, response_code: int) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO webhook_deliveries
                (webhook_id, event_type, payload, status, attempts, last_attempt, response_code)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (webhook_id, event_type, payload, status, attempts, time.time(), response_code))
            conn.commit()
