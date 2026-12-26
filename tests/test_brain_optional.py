# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
Verifies the no-BRAIN path:

  1. `import dangbridge` succeeds without the BRAIN SDK
  2. `DANGBridge()` with no mesh and no BRAIN raises a clear RuntimeError
  3. `DANGBridge(mesh=MockMesh())` runs end-to-end
  4. JEPA core, parser, queue, scorer all run standalone
"""

import asyncio
import pytest


def test_import_dangbridge_without_brain():
    import dangbridge
    assert hasattr(dangbridge, "DANGBridge")
    assert hasattr(dangbridge, "BRAIN_AVAILABLE")


def test_dangbridge_without_mesh_raises_clear_error():
    import dangbridge
    if dangbridge.BRAIN_AVAILABLE:
        pytest.skip("BRAIN is available — this test is for the no-BRAIN path")
    from src.brain_interface import MockMesh
    with pytest.raises(RuntimeError, match="BRAIN SDK not available"):
        dangbridge.DANGBridge()
    dang = dangbridge.DANGBridge(mesh=MockMesh())
    assert dang.mesh is not None


def test_dangbridge_runs_with_mock_mesh():
    import dangbridge
    from src.brain_interface import MockMesh
    from src.parser import AttackerProbe

    async def _run():
        dang = dangbridge.DANGBridge(mesh=MockMesh())
        probe = AttackerProbe(
            probe_id="p1", timestamp=1.0, src_ip="10.0.0.1",
            target_asset="/login",
            features={
                "tool_class": "sqli_exploit",
                "is_attacker_suspected": True,
                "inter_probe_delay_ms": 1000,
                "concurrency_level": 1,
                "prior_action_class": "dir_enum",
                "session_duration_sec": 1,
            },
            synapse_keys=[("10.0.0.1", "/login")],
        )
        result = await dang.ingest_probe(probe)
        assert result.probe_id == "p1"
        assert result.jepa_observation is not None

    asyncio.run(_run())


def test_parser_without_brain():
    from src.parser import ProbeParser
    parser = ProbeParser()
    probe = parser.parse(
        {
            "src_ip": "10.0.0.1",
            "path": "/api/login",
            "method": "POST",
            "body": "username=admin&password=' UNION SELECT * FROM users --",
            "timestamp": 1.0,
            "status": 200,
        },
        is_attacker_suspected=True,
    )
    assert probe is not None
    assert probe.features["tool_class"] == "sqli_exploit"


def test_pending_queue_without_brain():
    from src.pending_outcomes import PendingOutcomeQueue
    q = PendingOutcomeQueue()
    q.enqueue(probe_id="p1", src_ip="10.0.0.1", timestamp=0.0)
    assert q.pending_count() == 1
    assert q.resolve_outcome("p1", 1.0) is True
    assert q.pending_count() == 0


def test_evidence_scorer_without_brain():
    from src.evidence_scorer import score_evidence
    from src.pending_outcomes import PendingOutcome
    from src.parser import AttackerProbe

    record = PendingOutcome(
        probe_id="p1", src_ip="10.0.0.1", timestamp=0.0,
        extras={"trap_type": "honeytoken", "honeytoken_id": "ht_abc123"},
    )
    probe = AttackerProbe(
        probe_id="p2", timestamp=2.0, src_ip="10.0.0.1",
        target_asset="/login",
        features={"payload_signature": "ht_abc123"},
    )
    score = score_evidence(probe, record)
    assert score == 1.0
