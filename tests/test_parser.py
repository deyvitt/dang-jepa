# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
Parser tests — pure, no BRAIN dependency.

Covers:
  - high-confidence payload classification (SQLi, cmd_inject, path_traversal, xss)
  - probe_generic fallback for anything not a known payload pattern
  - session state: inter_probe_delay_ms, concurrency_level, prior_action_class,
    session_duration_sec
  - synapse_keys construction
  - is_attacker_suspected pass-through
"""

import pytest

from src.parser import ProbeParser, AttackerProbe


def _raw(path="/api/login", body="", method="POST", src_ip="10.0.0.1",
         timestamp=1.0, query="", user_agent="test-agent"):
    return {
        "src_ip": src_ip,
        "path": path,
        "method": method,
        "body": body,
        "query": query,
        "headers": {"User-Agent": user_agent},
        "timestamp": timestamp,
        "status": 200,
    }


def test_sqli_classification():
    parser = ProbeParser()
    probe = parser.parse(
        _raw(body="username=admin&password=' UNION SELECT * FROM users --"),
        is_attacker_suspected=True,
    )
    assert probe is not None
    assert probe.features["tool_class"] == "sqli_exploit"
    assert probe.features["is_attacker_suspected"] is True


def test_xss_classification():
    parser = ProbeParser()
    probe = parser.parse(
        _raw(body="<script>alert('xss')</script>"),
        is_attacker_suspected=True,
    )
    assert probe.features["tool_class"] == "xss"


def test_cmd_inject_classification():
    parser = ProbeParser()
    probe = parser.parse(
        _raw(body="file=foo; cat /etc/passwd"),
        is_attacker_suspected=True,
    )
    assert probe.features["tool_class"] == "cmd_inject"


def test_path_traversal_classification():
    parser = ProbeParser()
    probe = parser.parse(
        _raw(path="/api/file", query="name=../../etc/passwd"),
        is_attacker_suspected=True,
    )
    assert probe.features["tool_class"] == "path_traversal"


def test_probe_generic_fallback():
    parser = ProbeParser()
    probe = parser.parse(
        _raw(path="/health", method="GET"),
        is_attacker_suspected=True,
    )
    assert probe.features["tool_class"] == "probe_generic"


def test_session_state_tracking():
    parser = ProbeParser()
    p1 = parser.parse(_raw(timestamp=100.0), is_attacker_suspected=True)
    p2 = parser.parse(_raw(timestamp=103.0), is_attacker_suspected=True)
    assert p1.features["inter_probe_delay_ms"] == -1      # first probe
    assert p2.features["inter_probe_delay_ms"] == 3000    # 3s gap
    assert p2.features["prior_action_class"] == p1.features["tool_class"]
    assert p2.features["session_duration_sec"] == 3


def test_synapse_keys():
    parser = ProbeParser()
    probe = parser.parse(
        _raw(path="/api/login", body="' UNION SELECT 1"),
        is_attacker_suspected=True,
    )
    keys = probe.synapse_keys
    assert ("10.0.0.1", "/api/login") in keys
    assert ("/api/login", "sqli_exploit") in keys


def test_is_attacker_suspected_passthrough():
    parser = ProbeParser()
    probe_false = parser.parse(_raw(), is_attacker_suspected=False)
    assert probe_false.features["is_attacker_suspected"] is False
    probe_true = parser.parse(_raw(src_ip="10.0.0.2"), is_attacker_suspected=True)
    assert probe_true.features["is_attacker_suspected"] is True


def test_missing_src_ip_returns_none():
    parser = ProbeParser()
    probe = parser.parse({"path": "/x"}, is_attacker_suspected=True)
    assert probe is None
