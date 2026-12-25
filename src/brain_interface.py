# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
brain_interface.py — abstract interface for the BRAIN SDK.

The public DANG repo ships this interface only. The real BRAIN SDK
(private, licensed, maintained by Wildnerve AI PLT) must be installed
separately and must satisfy this contract. The DANG code type-annotates
against these Protocols; runtime imports of `brain.*` are guarded by
BRAIN_AVAILABLE in dangbridge.py.

If you do not have a BRAIN licence, implement a mock mesh against
MeshProtocol and pass it to DANGBridge(mesh=...). The bridge accepts
any object that satisfies the protocol structurally.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class AdaptiveParameterProtocol(Protocol):
    """The AdaptiveParameter interface DANG relies on.

    The real BRAIN AdaptiveParameter is constructed as:

        AdaptiveParameter(name, objective, min_value, max_value,
                          initial_guess, seed_weight)

    and exposes `.value`, `.observe(value, outcome)`, `.has_observations`,
    `.to_dict()`, `.load_from_dict()`.

    DANG uses:
      - `.value`       — current learned value
      - `.observe(value, outcome)` — teach from an outcome
    """

    @property
    def value(self) -> Optional[float]: ...

    def observe(self, value: float, outcome: float) -> None: ...


@runtime_checkable
class MeshProtocol(Protocol):
    """The TreeRootMesh interface DANG relies on.

    The real BRAIN TreeRootMesh exposes a VNI graph, Hebbian plasticity,
    and the retrograde confirmation pass. DANG uses a narrow subset:

      - `.vnis`                  — Dict[str, VNI] (read/write .semantic_embedding)
      - `.refine(tensor, ...)`   — async turn step; returns (refined, vnis)
      - `.record_turn_outcome(...)` — retrograde confirmation
      - `._trap_efficacy_params` — Dict[str, AdaptiveParameter] (planner weights)
      - `._pending_boundary_observations` — list read by record_turn_outcome

    A mock mesh that implements these five things satisfies the protocol.
    """

    vnis: Dict[str, Any]

    async def refine(
        self,
        tensor,
        session_id: Optional[str] = None,
        user_id: str = "default",
        semantic_context: str = "",
        token_ids: Optional[List[int]] = None,
        embedding: Optional[List[float]] = None,
    ) -> Tuple[Any, List[str]]: ...

    def record_turn_outcome(
        self,
        activated_vni_ids: List[str],
        outcome: Optional[float],
        touched_synapse_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> Dict[str, int]: ...


# ═══════════════════════════════════════════════════════════════════════
# Minimal mock mesh for no-BRAIN runs / tests
# ═══════════════════════════════════════════════════════════════════════

class MockAdaptiveParameter:
    """A no-BRAIN stand-in for AdaptiveParameter.

    Implements the two methods DANG uses: `.value` and `.observe(value, outcome)`.
    The real AdaptiveParameter is a statistical learner; this one is a simple
    running mean of the observed `value` weighted by `outcome`. Good enough
    for tests; not a substitute for the real learner.
    """

    def __init__(
        self,
        name: str = "mock_param",
        objective: str = "separation",
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        initial_guess: Optional[float] = None,
        seed_weight: float = 0.5,
    ):
        self.name = name
        self.min_value = min_value
        self.max_value = max_value
        self._value = initial_guess
        self._n = 0

    @property
    def value(self) -> Optional[float]:
        return self._value

    @property
    def has_observations(self) -> bool:
        return self._n > 0

    def observe(self, value: float, outcome: float) -> None:
        v = float(value)
        o = float(outcome)
        if self._value is None:
            self._value = v
        else:
            # Exponentially-weighted running mean, weight = outcome
            w = max(0.0, min(1.0, o))
            self._value = (1 - w) * self._value + w * v
        if self.min_value is not None:
            self._value = max(self.min_value, self._value)
        if self.max_value is not None:
            self._value = min(self.max_value, self._value)
        self._n += 1


class MockVNI:
    """A no-BRAIN stand-in for VNI.

    Only the fields DANG reads/writes: `id`, `semantic_embedding`,
    `text_memory`, `trust`, `strength`, `user_id`.
    """

    def __init__(
        self,
        id: str,
        semantic_embedding: Optional[List[float]] = None,
        text_memory: str = "",
        user_id: str = "attacker",
    ):
        self.id = id
        self.semantic_embedding = semantic_embedding
        self.text_memory = text_memory
        self.trust = 0.5
        self.strength = 0.5
        self.user_id = user_id


class MockMesh:
    """A no-BRAIN stand-in for TreeRootMesh.

    Satisfies MeshProtocol structurally. Used in tests and by anyone who
    wants to run DANGBridge without a BRAIN licence. Produces a trivial
    VNI per `refine` call so the turn loop has something to activate.
    """

    def __init__(self):
        self.vnis: Dict[str, Any] = {}
        self._pending_boundary_observations: List[Any] = []
        self._trap_efficacy_params: Dict[str, Any] = {}
        self._refine_count = 0

    async def refine(
        self,
        tensor,
        session_id: Optional[str] = None,
        user_id: str = "default",
        semantic_context: str = "",
        token_ids: Optional[List[int]] = None,
        embedding: Optional[List[float]] = None,
    ) -> Tuple[Any, List[str]]:
        self._refine_count += 1
        vid = f"mock_vni_{self._refine_count}"
        if vid not in self.vnis:
            self.vnis[vid] = MockVNI(
                id=vid,
                semantic_embedding=embedding,
                text_memory=semantic_context or "",
                user_id=user_id,
            )
        return tensor, [vid]

    def record_turn_outcome(
        self,
        activated_vni_ids: List[str],
        outcome: Optional[float],
        touched_synapse_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> Dict[str, int]:
        return {
            "confirmed": 0,
            "demoted": 0,
            "promoted": 0,
            "pruned": 0,
            "silent": 1 if outcome is None else 0,
        }
