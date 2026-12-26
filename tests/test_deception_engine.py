"""
test_deception_engine.py — Tests for deception_engine.py
Verifies that the engine correctly gates deception, selects traps,
and generates the right extras for each trap type.
"""
import pytest
from unittest.mock import Mock
from src.deception_engine import DeceptionEngine, DeceptionPlan, TRAP_TYPES
from src.deception_planner import DeceptionPlanner
from src.parser import AttackerProbe
from src.pending_outcomes import AlwaysTrueGate, AlwaysFalseGate
from src.brain_interface import MockMesh


def _make_probe(is_attacker_suspected: bool = True, **features) -> AttackerProbe:
    """Helper: build a probe with given features."""
    return AttackerProbe(
        probe_id="probe_1",
        timestamp=1000.0,
        src_ip="10.0.0.1",
        target_asset="/login",
        features={"is_attacker_suspected": is_attacker_suspected, **features},
        synapse_keys=[("10.0.0.1", "/login")],
    )


# ── GATE LOGIC ──────────────────────────────────────────────────────────────
class TestGates:
    def test_scope_gate_false_returns_empty_plan(self):
        """If scope gate says no, return empty DeceptionPlan."""
        engine = DeceptionEngine(scope_gate=AlwaysFalseGate())
        probe = _make_probe()
        plan = engine.apply_deception(probe)
        assert plan.trap_id is None
        assert plan.trap_type is None
        assert plan.extras == {}

    def test_probe_flag_false_returns_empty_plan(self):
        """If probe.is_attacker_suspected=False, return empty DeceptionPlan."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        probe = _make_probe(is_attacker_suspected=False)
        plan = engine.apply_deception(probe)
        assert plan.trap_id is None
        assert plan.trap_type is None

    def test_both_gates_pass_returns_plan(self):
        """If both gates pass, return a valid DeceptionPlan."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        probe = _make_probe(is_attacker_suspected=True)
        plan = engine.apply_deception(probe)
        assert plan.trap_id is not None
        assert plan.trap_type is not None
        assert plan.trap_type in TRAP_TYPES


# ── TRAP SELECTION ──────────────────────────────────────────────────────────
class TestTrapSelection:
    def test_rotation_without_planner(self):
        """Without planner, engine rotates through trap types."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate(), planner=None)
        probe = _make_probe()
        
        # Run multiple times and collect trap types
        trap_types = set()
        for _ in range(10):
            plan = engine.apply_deception(probe)
            trap_types.add(plan.trap_type)
        
        # Should have seen at least 2 different trap types (rotation works)
        assert len(trap_types) >= 2, f"Rotation should produce variety, got {trap_types}"

    def test_planner_weights_used_when_attached(self):
        """With planner attached, engine uses learned weights."""
        mesh = MockMesh()
        planner = DeceptionPlanner(mesh=mesh)
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate(), planner=planner)
        
        # Create a simple mock parameter with a readable .value attribute
        class SimpleMockParam:
            def __init__(self, value=1.0):
                self.value = value
        
        # Replace the honeytoken parameter with a boosted weight
        planner._params_store["honeytoken"] = SimpleMockParam(10.0)
        
        probe = _make_probe()
        
        # Run multiple times and count trap types
        trap_counts = {}
        for _ in range(100):
            plan = engine.apply_deception(probe)
            trap_counts[plan.trap_type] = trap_counts.get(plan.trap_type, 0) + 1
        
        # Honeytoken should dominate (it has weight 10.0 vs 1.0 for others)
        # With weights [10, 1, 1, 1], honeytoken should get ~62.5% of selections
        assert trap_counts.get("honeytoken", 0) > 50, \
            f"Honeytoken should dominate with boosted weight, got {trap_counts}"

# ── EXTRAS GENERATION ───────────────────────────────────────────────────────
class TestExtrasGeneration:
    def test_honeytoken_extras(self):
        """Honeytoken extras include honeytoken_id."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        probe = _make_probe()
        
        # Force honeytoken by mocking _select_trap_type
        engine._select_trap_type = Mock(return_value="honeytoken")
        plan = engine.apply_deception(probe)
        
        assert plan.trap_type == "honeytoken"
        assert "honeytoken_id" in plan.extras
        assert plan.extras["trap_type"] == "honeytoken"

    def test_tarpit_extras(self):
        """Tarpit extras include tarpit_delay_ms."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        probe = _make_probe()
        
        engine._select_trap_type = Mock(return_value="tarpit")
        plan = engine.apply_deception(probe)
        
        assert plan.trap_type == "tarpit"
        assert "tarpit_delay_ms" in plan.extras
        assert plan.extras["tarpit_delay_ms"] == 5000

    def test_decoy_service_extras(self):
        """Decoy service extras include fake_cve_id."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        probe = _make_probe()
        
        engine._select_trap_type = Mock(return_value="decoy_service")
        plan = engine.apply_deception(probe)
        
        assert plan.trap_type == "decoy_service"
        assert "fake_cve_id" in plan.extras
        assert plan.extras["fake_cve_id"].startswith("CVE-")

    def test_cycle_induction_extras(self):
        """Cycle induction extras include target_asset and original_tool_class."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        probe = _make_probe(tool_class="sqli_exploit")
        
        engine._select_trap_type = Mock(return_value="cycle_induction")
        plan = engine.apply_deception(probe)
        
        assert plan.trap_type == "cycle_induction"
        assert "target_asset" in plan.extras
        assert "original_tool_class" in plan.extras
        assert plan.extras["target_asset"] == "/login"
        assert plan.extras["original_tool_class"] == "sqli_exploit"


# ── LIFECYCLE ───────────────────────────────────────────────────────────────
class TestLifecycle:
    def test_stats_returns_rotation_info(self):
        """stats() returns rotation index and tactic rotation."""
        engine = DeceptionEngine(scope_gate=AlwaysTrueGate())
        stats = engine.stats()
        assert "rotation_index" in stats
        assert "tactic_rotation" in stats
        assert "fake_cve_pool_size" in stats
        assert stats["fake_cve_pool_size"] > 0
