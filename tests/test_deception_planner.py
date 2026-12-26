"""
test_evidence_scorer.py — Tests for evidence_scorer.py
Verifies that the scorer correctly maps deception artifacts to outcomes:
  1.0  — trap fired perfectly
  0.7  — tarpit engaged / cycle induction
  0.3  — suspicion / evasion
  None — no evidence yet
"""
import pytest
from unittest.mock import Mock
from src.evidence_scorer import score_evidence, make_score_fn
from src.parser import AttackerProbe
from src.pending_outcomes import PendingOutcome


def _make_probe(**features) -> AttackerProbe:
    """Helper: build a probe with given features."""
    return AttackerProbe(
        probe_id="probe_new",
        timestamp=1000.0,
        src_ip="10.0.0.1",
        target_asset="/login",
        features=features,
        synapse_keys=[("10.0.0.1", "/login")],
    )


def _make_record(trap_type: str, **extras) -> PendingOutcome:
    """Helper: build a pending record with given extras."""
    record = PendingOutcome(
        probe_id="probe_old",
        src_ip="10.0.0.1",
        timestamp=900.0,
        trap_id="trap_123",
    )
    record.extras = {"trap_type": trap_type, **extras}
    return record


# ── HONEYTOKEN ──────────────────────────────────────────────────────────────
class TestHoneytoken:
    def test_honeytoken_in_payload(self):
        """Attacker uses the honeytoken in payload -> 1.0."""
        probe = _make_probe(payload_signature="api_key=ht_abc123def456")
        record = _make_record("honeytoken", honeytoken_id="ht_abc123def456")
        assert score_evidence(probe, record) == 1.0

    def test_honeytoken_in_path(self):
        """Attacker hits the honeytoken URL -> 1.0."""
        probe = _make_probe(path="/api/secret/ht_abc123def456")
        record = _make_record("honeytoken", honeytoken_id="ht_abc123def456")
        assert score_evidence(probe, record) == 1.0

    def test_honeytoken_not_used(self):
        """Attacker ignores the honeytoken -> None (leave pending)."""
        probe = _make_probe(payload_signature="normal_request")
        record = _make_record("honeytoken", honeytoken_id="ht_abc123def456")
        assert score_evidence(probe, record) is None

    def test_honeytoken_missing_id(self):
        """Record has no honeytoken_id -> None."""
        probe = _make_probe(payload_signature="ht_abc123def456")
        record = _make_record("honeytoken")  # no honeytoken_id
        assert score_evidence(probe, record) is None


# ── TARPIT ──────────────────────────────────────────────────────────────────
class TestTarpit:
    def test_tarpit_slow_delay(self):
        """Attacker is stuck in tarpit (delay > 5000ms) -> 0.7."""
        probe = _make_probe(inter_probe_delay_ms=6000)
        record = _make_record("tarpit")
        assert score_evidence(probe, record) == 0.7

    def test_tarpit_long_session(self):
        """Attacker burns budget in tarpit (session > 60s) -> 0.7."""
        probe = _make_probe(session_duration_sec=120)
        record = _make_record("tarpit")
        assert score_evidence(probe, record) == 0.7

    def test_tarpit_fast_exit(self):
        """Attacker exits tarpit quickly -> None (no evidence)."""
        probe = _make_probe(inter_probe_delay_ms=1000, session_duration_sec=10)
        record = _make_record("tarpit")
        assert score_evidence(probe, record) is None


# ── DECOY SERVICE ───────────────────────────────────────────────────────────
class TestDecoyService:
    def test_decoy_fake_cve_exploited(self):
        """Attacker tries to exploit the fake CVE -> 1.0."""
        probe = _make_probe(payload_signature="CVE-2024-1234 exploit")
        record = _make_record("decoy_service", fake_cve_id="CVE-2024-1234")
        assert score_evidence(probe, record) == 1.0

    def test_decoy_quick_disconnect(self):
        """Attacker hits decoy and bails quickly -> 0.3 (suspicion)."""
        probe = _make_probe(inter_probe_delay_ms=50)
        record = _make_record("decoy_service", fake_cve_id="CVE-2024-1234")
        assert score_evidence(probe, record) == 0.3

    def test_decoy_normal_behavior(self):
        """Attacker hits decoy but doesn't exploit or bail -> None."""
        probe = _make_probe(inter_probe_delay_ms=500)
        record = _make_record("decoy_service", fake_cve_id="CVE-2024-1234")
        assert score_evidence(probe, record) is None


# ── CYCLE INDUCTION ─────────────────────────────────────────────────────────
class TestCycleInduction:
    def test_cycle_same_target_and_tool(self):
        """Attacker reuses same tool on same target -> 0.7."""
        probe = AttackerProbe(
            probe_id="probe_new",
            timestamp=1000.0,
            src_ip="10.0.0.1",
            target_asset="/admin",
            features={"tool_class": "sqli_exploit"},
            synapse_keys=[("10.0.0.1", "/admin")],
        )
        record = _make_record("cycle_induction",
                              target_asset="/admin",
                              original_tool_class="sqli_exploit")
        assert score_evidence(probe, record) == 0.7

    def test_cycle_different_target(self):
        """Attacker pivots to different target -> None."""
        probe = AttackerProbe(
            probe_id="probe_new",
            timestamp=1000.0,
            src_ip="10.0.0.1",
            target_asset="/api",
            features={"tool_class": "sqli_exploit"},
            synapse_keys=[("10.0.0.1", "/api")],
        )
        record = _make_record("cycle_induction",
                              target_asset="/admin",
                              original_tool_class="sqli_exploit")
        assert score_evidence(probe, record) is None

    def test_cycle_different_tool(self):
        """Attacker switches tools -> None."""
        probe = AttackerProbe(
            probe_id="probe_new",
            timestamp=1000.0,
            src_ip="10.0.0.1",
            target_asset="/admin",
            features={"tool_class": "xss"},
            synapse_keys=[("10.0.0.1", "/admin")],
        )
        record = _make_record("cycle_induction",
                              target_asset="/admin",
                              original_tool_class="sqli_exploit")
        assert score_evidence(probe, record) is None


# ── EDGE CASES ──────────────────────────────────────────────────────────────
class TestEdgeCases:
    def test_missing_trap_type(self):
        """Record has no trap_type -> None."""
        probe = _make_probe()
        record = PendingOutcome(
            probe_id="probe_old",
            src_ip="10.0.0.1",
            timestamp=900.0,
            trap_id="trap_123",
        )
        record.extras = {}  # no trap_type
        assert score_evidence(probe, record) is None

    def test_unknown_trap_type(self):
        """Unknown trap_type -> None (leave pending)."""
        probe = _make_probe()
        record = _make_record("unknown_future_trap")
        assert score_evidence(probe, record) is None


# ── ADAPTER ─────────────────────────────────────────────────────────────────
class TestMakeScoreFn:
    def test_adapter_returns_callable(self):
        """make_score_fn returns a callable that takes a record."""
        probe = _make_probe(payload_signature="ht_abc123def456")
        score_fn = make_score_fn(probe)
        assert callable(score_fn)

    def test_adapter_closes_over_probe(self):
        """The adapter correctly closes over the new_probe."""
        probe = _make_probe(payload_signature="ht_abc123def456")
        score_fn = make_score_fn(probe)
        record = _make_record("honeytoken", honeytoken_id="ht_abc123def456")
        assert score_fn(record) == 1.0
