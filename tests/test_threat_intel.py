# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
test_threat_intel.py — End-to-end test of Phase 2 passive reconnaissance.

Verifies:
1. SyntheticARTEXGenerator produces valid AttackerProbe-compatible dicts
2. ThreatSignature dataclass works correctly
3. DANGBridge.ingest_threat_intel() adjusts thresholds as expected
4. The full pipeline: generator → signature → bridge → calibrated state
"""
import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.brain_interface import MockMesh
from dangbridge import DANGBridge
from src.threat_intel import SyntheticARTEXGenerator, ThreatSignature


def test_synthetic_generator():
    """Test that the generator produces valid probe dicts."""
    print("=" * 60)
    print("TEST 1: SyntheticARTEXGenerator")
    print("=" * 60)

    gen = SyntheticARTEXGenerator(seed=42)

    # Single probes
    recon = gen.generate_reconnaissance_probe()
    exploit = gen.generate_exploitation_probe()
    swarm = gen.generate_swarm_probe()
    exfil = gen.generate_exfiltration_probe()

    for name, probe in [("recon", recon), ("exploit", exploit),
                        ("swarm", swarm), ("exfil", exfil)]:
        assert "probe_id" in probe, f"{name} missing probe_id"
        assert "timestamp" in probe, f"{name} missing timestamp"
        assert "src_ip" in probe, f"{name} missing src_ip"
        assert "features" in probe, f"{name} missing features"
        assert "synapse_keys" in probe, f"{name} missing synapse_keys"
        print(f"  ✓ {name}: {probe['probe_id']}")

    # Multi-stage attack
    sequence = gen.generate_multistage_attack()
    assert len(sequence) == 3, f"Expected 3 stages, got {len(sequence)}"
    assert sequence[0]["session_id"] == sequence[1]["session_id"], "Session IDs should match"
    print(f"  ✓ multistage: {len(sequence)} stages, shared session")

    # Threat signature
    sig = gen.generate_threat_signature("exploitation", "high")
    assert sig["name"] == "synthetic_exploitation_attack"
    assert sig["severity"] == "high"
    assert sig["recommended_trap"] == "honeytoken"
    assert sig["synthetic_probe"] is not None
    print(f"  ✓ threat_signature: {sig['name']} (severity={sig['severity']})")
    print()

def test_threat_signature_dataclass():
    """Test ThreatSignature dataclass."""
    print("=" * 60)
    print("TEST 2: ThreatSignature dataclass")
    print("=" * 60)

    sig = ThreatSignature(
        name="test_threat",
        severity="high",
        source="test_source",
        recommended_trap="tarpit",
        energy_threshold_adjustment=0.7,
    )

    assert sig.name == "test_threat"
    assert sig.severity == "high"
    assert sig.recommended_trap == "tarpit"

    # Test to_dict()
    d = sig.to_dict()
    assert d["name"] == "test_threat"
    assert d["severity"] == "high"
    print(f"  ✓ ThreatSignature: {sig.name}")
    print(f"  ✓ to_dict(): {list(d.keys())}")
    print()

async def test_ingest_threat_intel():
    """Test DANGBridge.ingest_threat_intel() end-to-end."""
    print("=" * 60)
    print("TEST 3: DANGBridge.ingest_threat_intel()")
    print("=" * 60)

    # -- Clean up state directory BEFORE creating the bridge --
    # This ensures each test starts with a fresh state
    import shutil
    if os.path.exists("./test_dang_state"):
        shutil.rmtree("./test_dang_state")
        
    # Create a bridge with mock mesh
    mesh = MockMesh()
    bridge = DANGBridge(mesh=mesh, state_dir="./test_dang_state")

    # Record initial state
    # Note: initial value is 0.0 (no threshold set), but the *baseline* for
    # adjustment is 1.0 (used when value is 0.0 or None via `or 1.0` fallback)
    initial_stored = bridge._jepa_energy_threshold_param.value
    initial_demand = bridge._spawn_demand_param.value
    baseline_threshold = 1.0  # The baseline used when stored value is 0.0/None
    print(f"  Initial stored threshold: {initial_stored}")
    print(f"  Baseline threshold (for adjustment): {baseline_threshold}")
    print(f"  Initial spawn demand: {initial_demand}")

    # Generate a high-severity threat signature
    gen = SyntheticARTEXGenerator(seed=42)
    sig = gen.generate_threat_signature("exploitation", "high")
    expected_adjustment = sig["energy_threshold_adjustment"]  # 0.7 for exploitation
    print(f"  Expected adjustment multiplier: {expected_adjustment}")

    # Ingest it
    result = await bridge.ingest_threat_intel(sig, severity="high")

    print(f"  ✓ ingest_threat_intel result: {result['status']}")
    print(f"  ✓ Energy threshold adjusted: {result['energy_threshold_adjusted']}")
    print(f"  ✓ Spawn demand adjusted: {result['spawn_demand_adjusted']}")
    print(f"  ✓ Planner prewarmed: {result['planner_prewarmed']}")

    # Verify thresholds changed
    new_threshold = bridge._jepa_energy_threshold_param.value
    new_demand = bridge._spawn_demand_param.value
    print(f"  New stored threshold: {new_threshold}")
    print(f"  New spawn demand: {new_demand}")

    # ── Correct assertions ──
    # The threshold should be ~baseline * adjustment (0.7 for exploitation)
    # Allow small floating-point tolerance
    expected_new = baseline_threshold * expected_adjustment
    assert abs(new_threshold - expected_new) < 0.01, (
        f"Threshold should be ~{expected_new}, got {new_threshold}"
    )
    print(f"  ✓ Threshold correctly adjusted: {baseline_threshold} * {expected_adjustment} = {new_threshold:.4f}")

    # Spawn demand should have increased
    if initial_demand is not None and new_demand is not None:
        assert new_demand > initial_demand, "Spawn demand should increase"
        print(f"  ✓ Spawn demand increased: {initial_demand:.4f} → {new_demand:.4f}")

    # Cleanup
    import shutil
    if os.path.exists("./test_dang_state"):
        shutil.rmtree("./test_dang_state")
    print()

async def test_full_pipeline():
    """Test the full pipeline: generator → signature → bridge → calibrated state."""
    print("=" * 60)
    print("TEST 4: Full Pipeline (generator → bridge → calibrated)")
    print("=" * 60)

    mesh = MockMesh()
    bridge = DANGBridge(mesh=mesh, state_dir="./test_dang_state_pipeline")
    gen = SyntheticARTEXGenerator(seed=123)

    # Simulate a series of threat intel reports
    threats = [
        ("reconnaissance", "medium"),
        ("exploitation", "high"),
        ("swarm", "critical"),
    ]

    for attack_type, severity in threats:
        sig = gen.generate_threat_signature(attack_type, severity)
        result = await bridge.ingest_threat_intel(sig, severity=severity)
        print(f"  ✓ {attack_type} ({severity}): "
              f"threshold={result.get('new_energy_threshold', 'N/A')}, "
              f"demand={result.get('new_spawn_demand', 'N/A')}")

    # Final state
    print(f"\n  Final state:")
    print(f"    energy_threshold: {bridge._jepa_energy_threshold_param.value}")
    print(f"    spawn_demand: {bridge._spawn_demand_param.value}")

    # Cleanup
    import shutil
    if os.path.exists("./test_dang_state_pipeline"):
        shutil.rmtree("./test_dang_state_pipeline")
    print()

def main():
    print("\n" + "=" * 60)
    print("  PHASE 2 PASSIVE RECONNAISSANCE — INTEGRATION TEST")
    print("=" * 60 + "\n")

    # Sync tests
    test_synthetic_generator()
    test_threat_signature_dataclass()

    # Async tests
    asyncio.run(test_ingest_threat_intel())
    asyncio.run(test_full_pipeline())

    print("=" * 60)
    print("  ALL TESTS PASSED ✓")
    print("=" * 60)

if __name__ == "__main__":
    main()
