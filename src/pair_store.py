# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
pair_store.py — Database-agnostic storage for JEPA training pairs.

The PairStoreProtocol defines the contract. DANGBridge uses it to persist
(s_x, s_y, z, outcome) pairs across restarts and scale beyond memory limits.

Reference implementations:
- InMemoryPairStore: Default for tests, no persistence
- SQLitePairStore: Production default, single-file, no dependencies

Developers can implement the protocol for PostgreSQL, MongoDB, Redis, etc.
"""
from __future__ import annotations
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple
import numpy as np


@dataclass
class StoredPair:
    """Serializable JEPA training pair for database storage."""
    s_x: bytes          # numpy array serialized
    s_y: bytes
    z: bytes
    dim: int
    probe_id: str
    timestamp: float
    outcome: Optional[float] = None
    trap_id: Optional[str] = None
    session_id: Optional[str] = None
    src_ip: Optional[str] = None
    
    @classmethod
    def from_jepa_pair(cls, pair, probe_id: str, timestamp: float, 
                       outcome: Optional[float] = None, trap_id: Optional[str] = None,
                       session_id: Optional[str] = None, src_ip: Optional[str] = None) -> StoredPair:
        """Convert JEPAPair to StoredPair."""
        return cls(
            s_x=pair.s_x.tobytes(),
            s_y=pair.s_y.tobytes(),
            z=pair.z.tobytes(),
            dim=pair.dim,
            probe_id=probe_id,
            timestamp=timestamp,
            outcome=outcome,
            trap_id=trap_id,
            session_id=session_id,
            src_ip=src_ip,
        )
    
    def to_jepa_pair(self):
        """Convert back to JEPAPair."""
        from dangbridge import JEPAPair
        return JEPAPair(
            s_x=np.frombuffer(self.s_x, dtype=np.float32),
            s_y=np.frombuffer(self.s_y, dtype=np.float32),
            z=np.frombuffer(self.z, dtype=np.float32),
            dim=self.dim,
            probe_id=self.probe_id,
            timestamp=self.timestamp,
            outcome=self.outcome,
        )


class PairStoreProtocol(Protocol):
    """Database-agnostic storage for JEPA training pairs.
    
    Developers implement this for their database backend.
    DANGBridge uses it transparently via dependency injection.
    """
    
    def append(self, pair: StoredPair) -> None:
        """Store a training pair."""
        ...
    
    def batch(self, dim: int, n: int) -> List[StoredPair]:
        """Sample n pairs for the given dimension (for calibration)."""
        ...
    
    def count(self, dim: int) -> int:
        """Count pairs for the given dimension."""
        ...
    
    def dims(self) -> List[int]:
        """List all dimensions with stored pairs."""
        ...
    
    def update_outcome(self, probe_id: str, outcome: float) -> None:
        """Update the outcome for a stored pair (delayed outcome resolution)."""
        ...
    
    def query_by_src_ip(self, src_ip: str, limit: int = 100) -> List[StoredPair]:
        """Query pairs by source IP (for evidence matching)."""
        ...


class InMemoryPairStore:
    """In-memory implementation for tests. No persistence."""
    
    def __init__(self, max_per_dim: int = 10000):
        self._by_dim: Dict[int, List[StoredPair]] = {}
        self._max = int(max_per_dim)
    
    def append(self, pair: StoredPair) -> None:
        bucket = self._by_dim.setdefault(pair.dim, [])
        bucket.append(pair)
        if len(bucket) > self._max:
            del bucket[: len(bucket) - self._max]
    
    def batch(self, dim: int, n: int) -> List[StoredPair]:
        bucket = self._by_dim.get(dim, [])
        if not bucket:
            return []
        idx = np.random.choice(len(bucket), size=min(n, len(bucket)), replace=False)
        return [bucket[i] for i in idx]
    
    def count(self, dim: int) -> int:
        return len(self._by_dim.get(dim, []))
    
    def dims(self) -> List[int]:
        return sorted(self._by_dim.keys())
    
    def update_outcome(self, probe_id: str, outcome: float) -> None:
        for bucket in self._by_dim.values():
            for pair in bucket:
                if pair.probe_id == probe_id:
                    pair.outcome = outcome
                    return
    
    def query_by_src_ip(self, src_ip: str, limit: int = 100) -> List[StoredPair]:
        results = []
        for bucket in self._by_dim.values():
            for pair in bucket:
                if pair.src_ip == src_ip:
                    results.append(pair)
                    if len(results) >= limit:
                        return results
        return results


class SQLitePairStore:
    """SQLite implementation for production. Single-file, no dependencies."""
    
    def __init__(self, db_path: str = "./dang_state/pairs.db", max_per_dim: int = 10000):
        self.db_path = db_path
        self.max_per_dim = int(max_per_dim)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
    
    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dim INTEGER NOT NULL,
                    probe_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    s_x BLOB NOT NULL,
                    s_y BLOB NOT NULL,
                    z BLOB NOT NULL,
                    outcome REAL,
                    trap_id TEXT,
                    session_id TEXT,
                    src_ip TEXT,
                    UNIQUE(probe_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_pairs_dim ON pairs(dim)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_pairs_src_ip ON pairs(src_ip)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_pairs_probe_id ON pairs(probe_id)
            """)
            conn.commit()
        finally:
            conn.close()
    
    def append(self, pair: StoredPair) -> None:
        """Store a training pair. Enforces max_per_dim by deleting oldest."""
        conn = sqlite3.connect(self.db_path)
        try:
            # Check count for this dimension
            cursor = conn.execute("SELECT COUNT(*) FROM pairs WHERE dim = ?", (pair.dim,))
            count = cursor.fetchone()[0]
            
            # If at capacity, delete oldest
            if count >= self.max_per_dim:
                conn.execute("""
                    DELETE FROM pairs WHERE id IN (
                        SELECT id FROM pairs WHERE dim = ? 
                        ORDER BY timestamp ASC LIMIT 1
                    )
                """, (pair.dim,))
            
            # Insert new pair
            conn.execute("""
                INSERT OR REPLACE INTO pairs 
                (dim, probe_id, timestamp, s_x, s_y, z, outcome, trap_id, session_id, src_ip)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pair.dim, pair.probe_id, pair.timestamp,
                pair.s_x, pair.s_y, pair.z, pair.outcome,
                pair.trap_id, pair.session_id, pair.src_ip,
            ))
            conn.commit()
        finally:
            conn.close()
    
    def batch(self, dim: int, n: int) -> List[StoredPair]:
        """Sample n pairs for the given dimension."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute("""
                SELECT dim, probe_id, timestamp, s_x, s_y, z, outcome, trap_id, session_id, src_ip
                FROM pairs WHERE dim = ?
                ORDER BY RANDOM() LIMIT ?
            """, (dim, n))
            
            results = []
            for row in cursor.fetchall():
                results.append(StoredPair(
                    dim=row[0], probe_id=row[1], timestamp=row[2],
                    s_x=row[3], s_y=row[4], z=row[5],
                    outcome=row[6], trap_id=row[7], session_id=row[8], src_ip=row[9],
                ))
            return results
        finally:
            conn.close()
    
    def count(self, dim: int) -> int:
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute("SELECT COUNT(*) FROM pairs WHERE dim = ?", (dim,))
            return cursor.fetchone()[0]
        finally:
            conn.close()
    
    def dims(self) -> List[int]:
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute("SELECT DISTINCT dim FROM pairs ORDER BY dim")
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()
    
    def update_outcome(self, probe_id: str, outcome: float) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "UPDATE pairs SET outcome = ? WHERE probe_id = ?",
                (outcome, probe_id)
            )
            conn.commit()
        finally:
            conn.close()
    
    def query_by_src_ip(self, src_ip: str, limit: int = 100) -> List[StoredPair]:
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute("""
                SELECT dim, probe_id, timestamp, s_x, s_y, z, outcome, trap_id, session_id, src_ip
                FROM pairs WHERE src_ip = ?
                ORDER BY timestamp DESC LIMIT ?
            """, (src_ip, limit))
            
            results = []
            for row in cursor.fetchall():
                results.append(StoredPair(
                    dim=row[0], probe_id=row[1], timestamp=row[2],
                    s_x=row[3], s_y=row[4], z=row[5],
                    outcome=row[6], trap_id=row[7], session_id=row[8], src_ip=row[9],
                ))
            return results
        finally:
            conn.close()
