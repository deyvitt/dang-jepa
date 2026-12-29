# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

"""
dangbridge.py — DANGBridge (standalone)

Top-level orchestrator for the DANG defensive system. Owns:
  - the BRAIN mesh (TreeRootMesh) — attacker fingerprint graph
  - the JEPA core (encoder + EMA target + predictor) — next-probe prediction
  - the turn loop: ingest probe -> refine -> observe -> outcome -> calibrate
  - the structured observation that feeds BRAIN's AdaptiveParameter machinery

Does NOT depend on:
  - pumpbrain.py / Qwen / transformers / ProjectionBridge / RNSI
  - any LLM at inference time (the LLM semantic layer is optional, per
    whitepaper §6.2 — "in-loop at launch, removable when graph coverage
    suffices")

JEPA stays deterministic and fixed-dimension. BRAIN stays soft and
dimension-agnostic. This module is the only one that knows about both.
"""

from __future__ import annotations

#import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from src.pair_store import PairStoreProtocol, StoredPair, InMemoryPairStore, SQLitePairStore

import numpy as np
import torch

# BRAIN SDK — proprietary, licensed by Wildnerve AI PLT. Not shipped
# with this repository. If you have the SDK, it must be on sys.path
# (e.g. via PYTHONPATH or an installed package). If not, DANG still
# runs: pass a mock mesh to DANGBridge(mesh=...), or use the JEPA
# core / parser / queue / scorer standalone.
try:
    from brain.core.mesh import TreeRootMesh
    from brain.core.types import AdaptiveParameter
    BRAIN_AVAILABLE = True
except ImportError:
    BRAIN_AVAILABLE = False
    # TreeRootMesh and AdaptiveParameter are left unbound. Any accidental
    # use raises NameError (loud) — the BRAIN_AVAILABLE guard prevents it.
    # For no-BRAIN runs, use the mock mesh from src.brain_interface.

# When BRAIN is not installed, AdaptiveParameter is unbound. The mock
# from src.brain_interface gives the bridge a working stand-in so the
# JEPA energy parameters and deception-planner weights can still be
# constructed in no-BRAIN runs. Without this fallback, DANGBridge.__init__
# would raise NameError on the first AdaptiveParameter(...) call.
if not BRAIN_AVAILABLE:
    from src.brain_interface import MockAdaptiveParameter as AdaptiveParameter

# ─────────────────────────────────────────────────────────────────────
# Optional imports. Each group follows the same pattern:
#   - try: import the real names, set <NAME>_AVAILABLE = True
#   - except: leave the names UNBOUND (do not assign None) and set
#     <NAME>_AVAILABLE = False. The <NAME>_AVAILABLE guard prevents
#     any accidental use. Leaving names unbound means a misuse raises
#     NameError (loud) instead of None.x (quiet AttributeError).
# The one exception is AttackerProbe: it is used as a type annotation
# throughout this module, so a fallback dataclass is defined in its
# except block.
# ─────────────────────────────────────────────────────────────────────

# JEPA core
try:
    from src.encoder import ContextEncoder, EmaTargetEncoder
    from src.predictor import Predictor
    from src.jepa import JEPA
    from src.sigreg import embedding_variance, effective_rank
    JEPA_AVAILABLE = True
except ImportError:
    JEPA_AVAILABLE = False
    # Do NOT bind ContextEncoder / EmaTargetEncoder / Predictor / JEPA /
    # embedding_variance / effective_rank to None. Leave them unbound.
    # Use `if JEPA_AVAILABLE:` before any use.

# Parser + pending outcome queue + evidence scorer
try:
    from src.parser import AttackerProbe
    from src.pending_outcomes import PendingOutcomeQueue
    from src.evidence_scorer import make_score_fn
    PENDING_AVAILABLE = True
except ImportError:
    PENDING_AVAILABLE = False

    # AttackerProbe fallback — this module uses it as a type annotation
    # in several places (DefaultProbeEncoder.encode, DANGBridge.__init__,
    # ingest_probe). If parser.py is not on the path, define a minimal
    # stand-in so the module still imports. Field names must match
    # src/parser.py's AttackerProbe exactly.
    from dataclasses import dataclass as _dc, field as _f
    from typing import Any as _Any, Dict as _Dict, List as _List, Tuple as _Tuple, Optional as _Opt

# Learned probe encoder (Phase 1)
try:
    from src.probe_encoder import WindowedLearnedProbeEncoder
    LEARNED_ENCODER_AVAILABLE = True
except ImportError:
    LEARNED_ENCODER_AVAILABLE = False

    @_dc
    class AttackerProbe:  # minimal fallback if parser not on path
        probe_id: str = ""
        timestamp: float = 0.0
        src_ip: str = ""
        target_asset: str = ""
        features: _Dict[str, _Any] = _f(default_factory=dict)
        synapse_keys: _List[_Tuple[str, str]] = _f(default_factory=list)
        user_id: str = "attacker"
        session_id: _Opt[str] = None

    # PendingOutcomeQueue and make_score_fn are NOT bound to None —
    # the PENDING_AVAILABLE guard prevents their use.

# Deception Planner
try:
    from src.deception_planner import DeceptionPlanner
    PLANNER_AVAILABLE = True
except ImportError:
    PLANNER_AVAILABLE = False
    # Do NOT bind DeceptionPlanner to None. Use `if PLANNER_AVAILABLE:`
    # before any use.

# Deception Engine — decides what trap to serve for each probe.
try:
    from src.deception_engine import DeceptionEngine, DeceptionPlan
    DECEPTION_ENGINE_AVAILABLE = True
except ImportError:
    DECEPTION_ENGINE_AVAILABLE = False

# ═══════════════════════════════════════════════════════════════════════
# DATA TYPES
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class JEPAPair:
    """One (s_x, s_y, z, outcome) observation, dimension-tagged."""
    s_x: np.ndarray
    s_y: np.ndarray
    z: np.ndarray
    dim: int
    probe_id: str
    timestamp: float
    outcome: Optional[float] = None


@dataclass
class JEPAObservation:
    """Structured observation emitted to BRAIN's AdaptiveParameter machinery.

    Not just a scalar energy — BRAIN needs the diagnostics to distinguish
    complete collapse (energy near-constant) from uninformative energy
    (uncorrelated with outcome) from lazy z (z carries the answer, encoder
    is a pass-through).
    """
    energy: Optional[float]
    energy_variance: Optional[float]
    effective_rank: Optional[float]
    latent_dim: int
    input_dim: int
    collapse_flag: bool
    dim_mismatch: bool
    timestamp: float = field(default_factory=time.time)


@dataclass
class TurnResult:
    """What ingest_probe returns."""
    probe_id: str
    activated_vnis: List[str]
    touched_synapses: List[Tuple[str, str]]
    jepa_observation: Optional[JEPAObservation]
    outcome: Optional[float]
    trap_id: Optional[str] = None
    trap_type: Optional[str] = None    
    confirmation_stats: Optional[Dict[str, int]] = None
    calibrated: bool = False


# ═══════════════════════════════════════════════════════════════════════
# DEFAULT ENCODER — behavioral features -> vector
# ═══════════════════════════════════════════════════════════════════════

class DefaultProbeEncoder:
    """Default encoder: hashes the probe's feature dict to a fixed-dim vector.

    This is a placeholder — NOT a learned encoder. It exists so the bridge
    runs on synthetic probes before DANG's real behavioral encoder is built.
    The dimension is fixed at construction (D=256) so the JEPA encoder's
    input_dim is pinned on the first valid pair.

    Replace with DANG's real behavioral encoder when available: probe cadence,
    concurrency patterns, tool-usage sequences, intent ordering -> vector.
    """

    def __init__(self, dim: int = 256):
        self.dim = int(dim)

    def encode(self, probe: AttackerProbe) -> np.ndarray:
        # Deterministic hash of the sorted feature items -> normal vector
        items = sorted((str(k), str(v)) for k, v in probe.features.items())
        h = 2166136261
        for k, v in items:
            for ch in f"{k}={v};":
                h ^= ord(ch)
                h = (h * 16777619) & 0xFFFFFFFF
        rng = np.random.default_rng(h)
        return rng.standard_normal(self.dim).astype(np.float32)

    def __call__(self, probe: AttackerProbe) -> np.ndarray:
        """Make the encoder callable — mirrors LearnedProbeEncoder's
        nn.Module.__call__ interface. DANGBridge calls `self._encoder(probe)`;
        DefaultProbeEncoder must honour that convention."""
        return self.encode(probe)

# ═══════════════════════════════════════════════════════════════════════
# DRIFT DETECTOR — cross-time collapse detection
# ═══════════════════════════════════════════════════════════════════════
class DriftDetector:
    """Detects downward trends in energy_variance and eff_rank over time.
    
    Unlike a level detector (which fires on a single low-variance batch),
    this detector tracks the trend across multiple observations and only
    fires when there's a sustained downward drift. This prevents false
    positives on unrepresentative batches and avoids duplicating SADL's
    per-batch level control.
    
    The detector computes a simple trend: compare the recent window vs
    the older window. If the recent window is significantly lower, it's
    drift.
    
    This is DANG's cross-time memory — it does NOT import or call
    BRAIN's soul.py. The boundary is intentional.
    """
    
    def __init__(
        self,
        window_size: int = 20,
        min_trend_length: int = 5,
        trend_threshold: float = 0.5,
    ):
        """
        Args:
            window_size: Total history size to track
            min_trend_length: Minimum samples needed to compute a trend
            trend_threshold: Recent must be < (older * threshold) to count as drift
        """
        self.window_size = int(window_size)
        self.min_trend_length = int(min_trend_length)
        self.trend_threshold = float(trend_threshold)
        
        from collections import deque
        self.energy_variance_history: deque = deque(maxlen=window_size)
        self.eff_rank_history: deque = deque(maxlen=window_size)
    
    def update(
        self,
        energy_variance: Optional[float],
        eff_rank: Optional[float],
    ) -> bool:
        """Update history and detect drift.
        
        Returns True if drift is detected (sustained downward trend).
        """
        if energy_variance is not None:
            self.energy_variance_history.append(energy_variance)
        if eff_rank is not None:
            self.eff_rank_history.append(eff_rank)
        
        # Need enough data to compute a trend
        if len(self.energy_variance_history) < (2 * self.min_trend_length):
            return False
        
        # Compute trend for energy_variance
        recent_var = list(self.energy_variance_history)[-self.min_trend_length:]
        older_var = list(self.energy_variance_history)[-(2 * self.min_trend_length):-self.min_trend_length]
        
        avg_recent_var = sum(recent_var) / len(recent_var)
        avg_older_var = sum(older_var) / len(older_var)
        
        # Downward trend: recent is significantly lower than older
        variance_drift = (avg_older_var > 0) and (avg_recent_var < (avg_older_var * self.trend_threshold))
        
        # Compute trend for eff_rank (if available)
        rank_drift = False
        if len(self.eff_rank_history) >= (2 * self.min_trend_length):
            recent_rank = list(self.eff_rank_history)[-self.min_trend_length:]
            older_rank = list(self.eff_rank_history)[-(2 * self.min_trend_length):-self.min_trend_length]
            
            avg_recent_rank = sum(recent_rank) / len(recent_rank)
            avg_older_rank = sum(older_rank) / len(older_rank)
            
            rank_drift = (avg_older_rank > 0) and (avg_recent_rank < (avg_older_rank * self.trend_threshold))
        
        # Drift detected if either metric shows sustained downward trend
        return variance_drift or rank_drift
    
    def reset(self) -> None:
        """Clear history."""
        self.energy_variance_history.clear()
        self.eff_rank_history.clear()
    
    def stats(self) -> Dict[str, Any]:
        """Return drift detector state for diagnostics."""
        return {
            "window_size": self.window_size,
            "energy_variance_samples": len(self.energy_variance_history),
            "eff_rank_samples": len(self.eff_rank_history),
            "trend_threshold": self.trend_threshold,
        }
    
# ═══════════════════════════════════════════════════════════════════════
# DANGBridge
# ═══════════════════════════════════════════════════════════════════════
class DANGBridge:
    """Standalone DANG orchestrator: BRAIN + JEPA."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        mesh: Optional[TreeRootMesh] = None,
        encoder: Optional[Callable[[AttackerProbe], np.ndarray]] = None,
        outcome_fn: Optional[Callable[[AttackerProbe, "TurnResult"], Optional[float]]] = None,
        logger: Optional[logging.Logger] = None,
        latent_dim: int = 384,
        hidden_dim: int = 2048,
        z_dim: int = 192, # used to be 64, we initially thought 128 but lets try 192
        sigreg_weight: float = 0.1,
        sadl_weight: float = 0.05,
        state_dir: str = "./dang_state",
        max_pairs_per_dim: int = 10000,
        probe_encoder_dim: int = 256,
        use_learned_encoder: bool = False,
        pair_store: Optional[PairStoreProtocol] = None, # This is the dependency injection
    ):
        self.config = config or {}
        self.logger = logger or logging.getLogger("dangbridge")
        self.state_dir = state_dir
        os.makedirs(self.state_dir, exist_ok=True)

        # BRAIN mesh — the fingerprint graph. Reuse the existing TreeRootMesh.
        # BRAIN mesh — the fingerprint graph.
        # If BRAIN_AVAILABLE is False and mesh is None, raise a clear error
        # pointing to the README / Wildnerve AI PLT. If the caller passed a
        # mesh (real or mock), use it.
        if mesh is not None:
            self.mesh = mesh
        elif BRAIN_AVAILABLE:
            self.mesh = TreeRootMesh()
        else:
            raise RuntimeError(
                "BRAIN SDK not available and no mesh was passed. "
                "BRAIN is proprietary (Wildnerve AI PLT). To run without it, "
                "pass a mock mesh that satisfies src.brain_interface.MeshProtocol, "
                "e.g. `from src.brain_interface import MockMesh; DANGBridge(mesh=MockMesh())`. "
                "The JEPA core, parser, pending queue, and evidence scorer are "
                "runnable standalone — see README.md 'Running without BRAIN'."
            )
        # Same init the pumpbrain path needs — record_turn_outcome reads this
        if not hasattr(self.mesh, "_pending_boundary_observations"):
            self.mesh._pending_boundary_observations = []

        # Same init the pumpbrain path needs — record_turn_outcome reads this
        if not hasattr(self.mesh, "_pending_boundary_observations"):
            self.mesh._pending_boundary_observations = []

        # Probe encoder: behavioral features -> vector.
        # If use_learned_encoder=True, try to use WindowedLearnedProbeEncoder.
        # If it fails or use_learned_encoder=False, fall back to DefaultProbeEncoder.
        if encoder is not None:
            # Caller provided a custom encoder — use it
            self._encoder = encoder
            self.logger.info("Using custom encoder")
        elif use_learned_encoder and LEARNED_ENCODER_AVAILABLE:
            # Try to use the learned encoder
            try:
                self._encoder = WindowedLearnedProbeEncoder(
                    output_dim=probe_encoder_dim,
                    window_size=10,
                )
                self.logger.info(
                    "Using WindowedLearnedProbeEncoder (Phase 1)",
                    output_dim=probe_encoder_dim,
                    window_size=10,
                )
            except Exception as e:
                self.logger.warning(
                    f"WindowedLearnedProbeEncoder failed to initialize: {e}. "
                    f"Falling back to DefaultProbeEncoder."
                )
                self._encoder = DefaultProbeEncoder(dim=probe_encoder_dim)
        elif use_learned_encoder and not LEARNED_ENCODER_AVAILABLE:
            # Learned encoder requested but not available
            self.logger.warning(
                "use_learned_encoder=True but src.probe_encoder not available. "
                "Falling back to DefaultProbeEncoder."
            )
            self._encoder = DefaultProbeEncoder(dim=probe_encoder_dim)
        else:
            # Default: hash-based placeholder
            self._encoder = DefaultProbeEncoder(dim=probe_encoder_dim)
            self.logger.info(
                "Using DefaultProbeEncoder (placeholder)",
                dim=probe_encoder_dim,
            )

        # Outcome function: did the deception work? Default is None
        # (silent — no AdaptiveParameter teaching) until DANG's real
        # outcome signal is wired.
        self._outcome_fn = outcome_fn

        # JEPA hyperparameters
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.z_dim = int(z_dim)
        self.sigreg_weight = float(sigreg_weight)
        self.sadl_weight = float(sadl_weight)
        self.max_pairs_per_dim = int(max_pairs_per_dim)

        # JEPA core — constructed lazily when first valid pair pins input_dim
        self.jepa: Optional["JEPA"] = None
        self.input_dim: Optional[int] = None
        
        # Pair storage — database-agnostic
        if pair_store is not None:
            self._pair_store = pair_store
            self.logger.info("Using custom pair store")
        else:
            # Default to SQLite for production
            db_path = os.path.join(self.state_dir, "pairs.db")
            self._pair_store = SQLitePairStore(db_path=db_path, max_per_dim=max_pairs_per_dim)
            self.logger.info(f"Using SQLitePairStore at {db_path}")

        # Carry-over of the previous turn's s_y — next turn's s_x
        self._last_s_y: Optional[np.ndarray] = None
        self._last_s_y_dim: Optional[int] = None
        self._last_probe_id: Optional[str] = None

        # Recent energies for variance-based collapse detection
        self._recent_energies: List[float] = []
        self._recent_energy_max = 100

        # AdaptiveParameters — same idiom as pumpbrain's learners
        self._jepa_energy_param = AdaptiveParameter(
            "jepa_energy", "separation", 0.0, None, None, 0.5,
        )
        self._jepa_energy_threshold_param = AdaptiveParameter(
            "jepa_energy_threshold", "separation", 0.0, None, None, 0.5,
        )
        self._jepa_collapse_threshold_param = AdaptiveParameter(
            "jepa_collapse_threshold", "separation", 0.0, 1.0, 0.1, 0.5,
        )
        self._calibration_interval_param = AdaptiveParameter(
            "jepa_calibration_interval", "separation", 10.0, None, 50.0, 0.5,
        )

        # Drift detector — cross-time collapse detection
        # Replaces the level detector with a trend-based detector that
        # only fires on sustained downward drift, not single-batch anomalies.
        # This is DANG's cross-time memory — it does NOT import or call
        # BRAIN's soul.py. The boundary is intentional.
        self._drift_detector = DriftDetector(
            window_size=20,
            min_trend_length=5,
            trend_threshold=0.5,
        )
        
        # Spawn demand — population-level diversity demand.
        # DANG tracks this and writes it to the mesh so BRAIN's factory can read it.
        # Mirrors the DeceptionPlanner pattern: state lives on the mesh, DANG updates it.
        self._spawn_demand_param = AdaptiveParameter(
            "spawn_demand",
            "separation",
            0.05,      # min_value: structural floor (at least some diversity required)
            1.0,       # max_value: ceiling (1.0 = completely novel)
            0.3,       # initial_guess: moderate demand to start
            0.5,       # seed_weight
        )
        
        # Write to the mesh so BRAIN's factory can read it
        if self.mesh is not None:
            if not hasattr(self.mesh, "_spawn_demand_param"):
                self.mesh._spawn_demand_param = self._spawn_demand_param
            else:
                # Mesh already has one (e.g., from a previous DANGBridge instance)
                # Use the mesh's version to maintain continuity
                self._spawn_demand_param = self.mesh._spawn_demand_param

        self._calibration_counter = 0
        self._last_observation: Optional[JEPAObservation] = None
        self._observation_by_probe: Dict[str, JEPAObservation] = {}

        # Pending outcome queue — delayed outcome signal.
        # Probes are enqueued on ingest; a later probe from the same
        # src_ip may resolve an earlier one via evidence_scorer.
        if PENDING_AVAILABLE:
            self.pending = PendingOutcomeQueue(logger=self.logger)
            self.pending.register_resolution_callback(self._on_outcome_resolved)
        else:
            self.pending = None
            self.logger.warning("pending_outcomes not available — delayed outcomes disabled")

        # DeceptionPlanner — inline tactic selector. Observes the delayed
        # outcome and adjusts per-trap efficacy weights on the mesh.
        # Stateless; the weights live on the mesh. NOT BRAIN's soul.py.
        if PLANNER_AVAILABLE:
            self.planner = DeceptionPlanner(
                mesh=self.mesh,
                logger=self.logger,
            )
        else:
            self.planner = None
            self.logger.warning("DeceptionPlanner not available")

        # DeceptionEngine — decides what trap (if any) to serve.
        # Wires in the DeceptionPlanner so tactic selection is learned,
        # not just a dumb rotation.
        if DECEPTION_ENGINE_AVAILABLE:
            from src.pending_outcomes import AlwaysTrueGate
            self.deception = DeceptionEngine(
                scope_gate=AlwaysTrueGate(),
                planner=self.planner,  # ← THIS IS THE KEY WIRING
                logger=self.logger,
            )
        else:
            self.deception = None
            self.logger.warning("DeceptionEngine not available")

        # Try to restore JEPA state if it exists
        self._load_state()

        self.logger.info(
            "DANGBridge initialized (standalone)",
            jepa_available=JEPA_AVAILABLE,
            latent_dim=self.latent_dim,
            z_dim=self.z_dim,
        )

    # ── Encoder wiring ───────────────────────────────────────────────

    def attach_brain_encoder(self, input_dim: Optional[int] = None) -> None:
        """Pin input_dim and construct the JEPA core.

        If input_dim is None, infer it from the first VNI with a
        semantic_embedding; if none exists, stay inert until the first
        probe arrives and its encoded vector pins the dimension.
        """
        if not JEPA_AVAILABLE:
            self.logger.warning("JEPA package not available — bridge stays inert")
            return
        if input_dim is None:
            input_dim = self._infer_input_dim_from_mesh()
            if input_dim is None:
                self.logger.info(
                    "No VNI semantic_embedding yet — bridge stays inert"
                )
                return
        self._construct_jepa(int(input_dim))

    def _infer_input_dim_from_mesh(self) -> Optional[int]:
        for vni in self.mesh.vnis.values():
            emb = getattr(vni, "semantic_embedding", None)
            if emb is None:
                continue
            arr = np.asarray(emb)
            if arr.size == 0:
                continue
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            return int(arr.size)
        return None

    def _construct_jepa(self, input_dim: int) -> None:
        if not JEPA_AVAILABLE:
            self.logger.warning("JEPA package not available — cannot construct JEPA core")
            return
        if self.jepa is not None and self.input_dim == input_dim:
            return
        self.input_dim = int(input_dim)
        enc = ContextEncoder(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
        )
        tgt = EmaTargetEncoder(enc)
        pred = Predictor(
            latent_dim=self.latent_dim,
            z_dim=self.z_dim,
            hidden_dim=self.hidden_dim,
        )
        self.jepa = JEPA(enc, tgt, pred, sigreg_weight=self.sigreg_weight, sadl_weight=self.sadl_weight,)
        self.logger.info(
            "JEPA core constructed",
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
        )

    # ── Context embedding assembly ───────────────────────────────────

    def build_context_embedding(
        self,
        activated_vni_ids: List[str],
    ) -> Optional[np.ndarray]:
        """Mean-pool the semantic_embedding of the activated VNIs.

        Strict: if any VNI's embedding is a different dimension from the
        rest, return None — do not truncate, pad, or silently drop.
        Same discipline as semantic_similarity.cosine()'s shape guard.
        """
        if not activated_vni_ids:
            return None
        embs: List[np.ndarray] = []
        for vid in activated_vni_ids:
            vni = self.mesh.vnis.get(vid)
            if vni is None:
                continue
            emb = getattr(vni, "semantic_embedding", None)
            if emb is None:
                continue
            arr = np.asarray(emb, dtype=np.float32)
            if arr.size == 0:
                continue
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            embs.append(arr.reshape(-1))
        if not embs:
            return None
        dims = {int(e.size) for e in embs}
        if len(dims) > 1:
            self.logger.warning(
                "Mixed-dimension activated VNIs — refusing to pool",
                dims=sorted(dims),
                n_vnis=len(embs),
            )
            return None
        return np.stack(embs, axis=0).mean(axis=0)
    
    def build_z_encoding(
        self,
        synapse_keys: List[Tuple[str, str]],
        activated_vni_ids: Optional[List[str]] = None,
    ) -> np.ndarray:
        """
        Encode the probe's touched synapses + BRAIN's long-range context
        into a fixed z_dim vector.
        
        This is how BRAIN injects its cumulative memory into JEPA's predictor.
        Without this, JEPA operates in isolation and risks representation collapse.
        
        The vector is split into 4 equal slices:
          [0:z_dim/4] — synapse keys hash (existing, low-info anchor)
          [z_dim/4:z_dim/2] — active VNI fingerprints (from BRAIN)
          [z_dim/2:3*z_dim/4] — deception-efficacy weights (from planner)
          [3*z_dim/4:z_dim] — modulation + population state (from soul.py)
        """
        if self.z_dim <= 0:
            return np.zeros((0,), dtype=np.float32)
        
        slice_size = max(1, self.z_dim // 4)
        z_parts = []
        
        # ── Slice 1: Synapse keys hash (existing) ──
        if synapse_keys:
            keys_sorted = sorted((str(a), str(b)) for a, b in synapse_keys)
            h = 2166136261
            for a, b in keys_sorted:
                for ch in f"{a}->{b};":
                    h ^= ord(ch)
                    h = (h * 16777619) & 0xFFFFFFFF
            rng = np.random.default_rng(h)
            z_parts.append(rng.standard_normal(slice_size).astype(np.float32))
        else:
            z_parts.append(np.zeros(slice_size, dtype=np.float32))
        
        # ── Slice 2: Active VNI fingerprints ──
        # Which attacker behavioral patterns are currently active in BRAIN
        vni_features = []
        if activated_vni_ids and self.mesh is not None:
            for vid in activated_vni_ids[:10]:  # Cap at 10 VNIs
                vni = self.mesh.vnis.get(vid)
                if vni:
                    vni_features.extend([
                        float(getattr(vni, 'strength', 0.0) or 0.0),
                        float(getattr(vni, 'activation_count', 0) or 0) / 100.0,  # Normalize
                    ])
        while len(vni_features) < slice_size:
            vni_features.append(0.0)
        z_parts.append(np.array(vni_features[:slice_size], dtype=np.float32))
        
        # ── Slice 3: Deception-efficacy weights ──
        # Which traps have been successful — BRAIN's learned deception strategy
        efficacy_vec = []
        if hasattr(self.mesh, '_trap_efficacy_params'):
            for trap_type in ["honeytoken", "tarpit", "decoy_service", "cycle_induction"]:
                param = self.mesh._trap_efficacy_params.get(trap_type)
                efficacy_vec.append(float(param.value if param else 1.0))
        while len(efficacy_vec) < slice_size:
            efficacy_vec.append(1.0)
        z_parts.append(np.array(efficacy_vec[:slice_size], dtype=np.float32))
        
        # ── Slice 4: Modulation + population state ──
        # soul.py's current modulation + aggregate population statistics
        mod_vec = []
        if hasattr(self.mesh, 'get_hebbian_modulation'):
            mod_vec.append(float(self.mesh.get_hebbian_modulation()))
        else:
            mod_vec.append(1.0)
        
        if self.mesh is not None:
            total_vnis = len(self.mesh.vnis)
            
            # Use getattr to safely handle MockVNI which might lack these attributes
            active_vnis = sum(1 for v in self.mesh.vnis.values() if getattr(v, 'activation_count', 0) > 0)
            
            strengths = [getattr(v, 'strength', 0.0) for v in self.mesh.vnis.values() if getattr(v, 'strength', 0.0)]
            avg_strength = float(np.mean(strengths)) if strengths else 0.0
            
            mod_vec.extend([
                float(total_vnis) / 1000.0,
                float(active_vnis) / 100.0,
                float(avg_strength),
            ])
        else:
            mod_vec.extend([0.0, 0.0, 0.0])
        
        while len(mod_vec) < slice_size:
            mod_vec.append(0.0)
        z_parts.append(np.array(mod_vec[:slice_size], dtype=np.float32))
        
        # ── Concatenate and pad/truncate to z_dim ──
        z_concat = np.concatenate(z_parts)
        if len(z_concat) < self.z_dim:
            z_concat = np.pad(z_concat, (0, self.z_dim - len(z_concat)))
        else:
            z_concat = z_concat[:self.z_dim]
        
        return z_concat
    
    def _compute_marginal_diversity(self, candidate_embedding: List[float]) -> float:
        """
        Compute how much marginal diversity a candidate VNI would add.
        Returns 1.0 - max_cosine_similarity_to_existing_vnis.
        
        If max_similarity = 0.95, marginal_diversity = 0.05 (near-duplicate, reject).
        If max_similarity = 0.3, marginal_diversity = 0.7 (genuinely novel, accept).
        If mesh is empty, marginal_diversity = 1.0 (any VNI is maximally diverse).
        """
        if self.mesh is None or not self.mesh.vnis:
            return 1.0
        
        if not candidate_embedding:
            return 0.0
        
        try:
            from brain.learning.semantic_similarity import get_similarity_engine
            engine = get_similarity_engine()
        except ImportError:
            # Fallback: simple cosine similarity
            def _cosine(a, b):
                a_arr = np.asarray(a, dtype=np.float32)
                b_arr = np.asarray(b, dtype=np.float32)
                if a_arr.size == 0 or b_arr.size == 0:
                    return 0.0
                dot = float(np.dot(a_arr, b_arr))
                norm_a = float(np.linalg.norm(a_arr))
                norm_b = float(np.linalg.norm(b_arr))
                if norm_a < 1e-9 or norm_b < 1e-9:
                    return 0.0
                return dot / (norm_a * norm_b)
            engine = None
        
        max_similarity = 0.0
        for vni in self.mesh.vnis.values():
            vni_emb = getattr(vni, "semantic_embedding", None)
            if not vni_emb:
                continue
            try:
                if engine is not None:
                    sim = engine.cosine(candidate_embedding, vni_emb)
                else:
                    sim = _cosine(candidate_embedding, vni_emb)
                if sim > max_similarity:
                    max_similarity = sim
            except Exception:
                continue
        return 1.0 - max_similarity

    # ── Delayed outcome resolution callback ──────────────────────────
    def _on_outcome_resolved(
        self,
        probe_id: str,
        score: Optional[float],
        record=None,
    ) -> None:
        """Called by PendingOutcomeQueue when a probe resolves.

        score=None means silence-on-ambiguity (TTL expiry or explicit
        ambiguous) — skip the observe call entirely. Only teach BRAIN
        when we actually have evidence.

        score < 0.5 (0.3 = suspicion/evasion) is a *per-trap* signal,
        not a global energy signal — it means the specific trap failed
        to deceive, but detection succeeded. Routing it to the global
        jepa_energy_param would teach BRAIN to distrust valid energy
        signals whenever an attacker detects a trap. Log it for the
        incident record; do NOT teach the global AdaptiveParameters.
        Route to per-trap AdaptiveParameters once the Deception Tier
        exists.
        """
        if score is None:
            return

        # Route per-trap efficacy update — ALL non-None scores,
        # including 0.3. The trap_type comes from the record's extras.
        trap_type = None
        if record is not None:
            trap_type = record.extras.get("trap_type")
        if self.planner is not None and trap_type:
            try:
                self.planner.observe_outcome(trap_type, score)
            except Exception as e:
                self.logger.warning(
                    "planner.observe_outcome failed",
                    probe_id=probe_id, trap_type=trap_type, error=str(e),
                )

        # Global jepa_energy teaching — only for score >= 0.5.
        if score < 0.5:
            self.logger.info(
                "Suspicion/evasion outcome logged (not taught to global parameters)",
                probe_id=probe_id, score=score, trap_type=trap_type,
            )
            return

        obs = self._observation_by_probe.get(probe_id)
        if obs is None or obs.energy is None:
            self.logger.debug(
                "Outcome resolved but no energy observation",
                probe_id=probe_id, score=score,
            )
            return
        try:
            self._jepa_energy_param.observe(value=obs.energy, outcome=score)
        except Exception as e:
            self.logger.warning(
                "Delayed jepa_energy observe failed",
                probe_id=probe_id, error=str(e),
            )

    # ── The turn loop ────────────────────────────────────────────────

    async def ingest_probe(self, probe: AttackerProbe) -> TurnResult:
        """One attacker probe = one DANG turn.

        The full pipeline:
          1. Encode probe.features -> vector (DANG's encoder)
          2. mesh.refine(vector) -> activated_vnis, touched_synapses
          3. Pin VNI semantic_embedding from the probe vector
          4. build s_y from activated VNIs (mean-pool)
          5. build z from probe.synapse_keys
          6. If a previous s_y of the same dim exists, compute JEPA energy
          7. Teach AdaptiveParameters if outcome is not None
          8. mesh.record_turn_outcome(activated_vnis, outcome, touched_synapses)
          9. Carry s_y forward as next turn's s_x
          10. If should_calibrate(): calibrate()
        """
        start = time.time()

        # 0. Resolve any pending probes from this src_ip against the new probe.
        #    Evidence matching lives in evidence_scorer; the queue just
        #    dispatches. score=None leaves the record pending.
        if self.pending is not None and make_score_fn is not None:
            try:
                self.pending.resolve_by_src_ip(
                    probe.src_ip,
                    make_score_fn(probe, logger=self.logger),
                )
            except Exception as e:
                self.logger.warning(f"resolve_by_src_ip failed: {e}")

        # 1. Encode the probe
        emb = np.asarray(self._encoder(probe), dtype=np.float32).reshape(-1)
        if emb.size == 0:
            return TurnResult(
                probe_id=probe.probe_id,
                activated_vnis=[],
                touched_synapses=[],
                jepa_observation=None,
                outcome=None,
            )

        # ── Spawn-demand gating ──
        # Check if spawning a new VNI is justified by marginal diversity.
        # If not, skip the semantic side-channel by passing empty semantic_context.
        allow_spawn = True
        if self.mesh is not None and emb.size > 0:
            marginal_diversity = self._compute_marginal_diversity(emb.tolist())
            spawn_demand = float(self._spawn_demand_param.value or 0.3)
            
            if marginal_diversity < spawn_demand:
                allow_spawn = False
                self.logger.info(
                    "Spawn suppressed by spawn_demand",
                    marginal_diversity=round(marginal_diversity, 3),
                    spawn_demand=round(spawn_demand, 3),
                )
        
        # 2. Feed BRAIN
        tensor_input = torch.from_numpy(emb).unsqueeze(0).unsqueeze(0)
        try:
            _, vnis = await self.mesh.refine(
                tensor_input,
                session_id=probe.session_id or probe.probe_id,
                user_id=probe.user_id,
                # ← KEY: pass empty semantic_context if spawn is suppressed
                semantic_context=probe.probe_id if allow_spawn else "",
                token_ids=[],
                embedding=emb.tolist() if allow_spawn else None,
            )
        except Exception as e:
            self.logger.warning(f"mesh.refine failed: {e}")
            vnis = []

        activated_vni_ids = [str(v) for v in vnis]

        # 2.5. Deception Tier — decide what trap to serve.
        deception_plan = None
        if self.deception is not None:
            try:
                deception_plan = self.deception.apply_deception(probe)
            except Exception as e:
                self.logger.warning(f"apply_deception failed: {e}")
                deception_plan = None

        # 3. Pin the VNI's semantic_embedding from the probe vector
        for vid in activated_vni_ids:
            vni_obj = self.mesh.vnis.get(vid)
            if vni_obj is not None:
                vni_obj.semantic_embedding = emb.tolist()

        # 4. Build s_y (mean-pool over activated VNIs)
        s_y = self.build_context_embedding(activated_vni_ids)
        if s_y is None:
            # Fall back to the probe's own encoded vector as s_y so the
            # JEPA path still has a signal on turns where VNIs didn't spawn.
            s_y = emb
            s_y_dim = int(emb.size)
        else:
            s_y_dim = int(s_y.size)

        # Step 5: z from the probe's synapse keys + BRAIN's long-range context
        z = self.build_z_encoding(
            synapse_keys=probe.synapse_keys,
            activated_vni_ids=activated_vni_ids,  # ← NEW: pass active VNIs
        )

        # Pin the JEPA input_dim on first valid s_y
        if self.input_dim is None:
            self._construct_jepa(s_y_dim)

        dim_mismatch = (self.input_dim is not None and s_y_dim != self.input_dim)

        # 6. Compute JEPA energy if a previous s_y of the same dim exists
        energy: Optional[float] = None
        energy_variance: Optional[float] = None
        eff_rank: Optional[float] = None
        collapse = False

        if (
            not dim_mismatch
            and self._last_s_y is not None
            and self._last_s_y_dim == s_y_dim
            and self.jepa is not None
        ):
            s_x_t = torch.from_numpy(self._last_s_y).unsqueeze(0).float()
            s_y_t = torch.from_numpy(s_y).unsqueeze(0).float()
            z_t = torch.from_numpy(z).unsqueeze(0).float() if z.size > 0 else None

            with torch.no_grad():
                s_x_latent = self.jepa.encode_context(s_x_t)
                s_y_latent = self.jepa.encode_target(s_y_t)
                s_hat_y = self.jepa.predict(s_x_latent, z_t)
                energy = float(self.jepa.energy(s_hat_y, s_y_latent).item())

            try:
                diag = self.jepa.collapse_diagnostics(s_x_t)
                eff_rank = diag.get("effective_rank")
            except Exception:
                eff_rank = None

            self._recent_energies.append(energy)
            if len(self._recent_energies) > self._recent_energy_max:
                self._recent_energies = self._recent_energies[-self._recent_energy_max:]
                
            if len(self._recent_energies) >= 4:
                energy_variance = float(np.var(self._recent_energies))
               
                # Drift detector — cross-time collapse detection
                # Only fires on sustained downward trend, not single-batch anomalies
                drift_detected = self._drift_detector.update(energy_variance, eff_rank)
                
                # Also keep a level-based check as a fallback (for immediate collapse)
                collapse_thresh = self._jepa_collapse_threshold_param.value or 0.1
                level_collapse = (
                    energy_variance < collapse_thresh
                    or (eff_rank is not None and eff_rank < self.latent_dim * 0.1)
                )
                
                # Collapse flag: drift OR immediate level collapse
                collapse = drift_detected or level_collapse
                
                # If drift detected, increase spawn_demand (we need more diversity)
                if drift_detected:
                    try:
                        # Observe that drift happened — increase demand for spawning
                        self._spawn_demand_param.observe(
                            value=float(self._spawn_demand_param.value),
                            outcome=0.3,  # negative outcome — drift is bad
                        )
                        # Sync to mesh so BRAIN's dynamic_factory sees the updated demand
                        if self.mesh is not None:
                            self.mesh._spawn_demand_param = self._spawn_demand_param
                    except Exception as e:
                        self.logger.warning("spawn_demand observe failed: (e)")

            # Record the pair
            pair = JEPAPair(
                s_x=self._last_s_y.copy(),
                s_y=s_y.copy(),
                z=z.copy(),
                dim=s_y_dim,
                probe_id=probe.probe_id,
                timestamp=time.time(),
                outcome=None,  # filled after outcome_fn runs
            )
            self._append_pair(pair, probe)

        # 7. Compute outcome (if an outcome_fn was provided) and teach
        outcome: Optional[float] = None
        if self._outcome_fn is not None:
            try:
                # Provisional TurnResult for the outcome_fn to inspect
                provisional = TurnResult(
                    probe_id=probe.probe_id,
                    activated_vnis=activated_vni_ids,
                    touched_synapses=list(probe.synapse_keys),
                    jepa_observation=None,
                    outcome=None,
                )
                outcome = self._outcome_fn(probe, provisional)
            except Exception as e:
                self.logger.warning(f"outcome_fn failed: {e}")
                outcome = None

        if outcome is not None and energy is not None:
            try:
                self._jepa_energy_param.observe(value=energy, outcome=outcome)
            except Exception as e:
                self.logger.warning("jepa_energy observe failed", error=str(e))
            try:
                self._jepa_energy_threshold_param.observe(
                    value=self._jepa_energy_threshold_param.value or 0.0,
                    outcome=outcome,
                )
            except Exception as e:
                self.logger.warning("jepa_energy_threshold observe failed", error=str(e))
            if energy_variance is not None:
                try:
                    self._jepa_collapse_threshold_param.observe(
                        value=energy_variance, outcome=outcome,
                    )
                except Exception as e:
                    self.logger.warning("jepa_collapse_threshold observe failed", error=str(e))

        # Update the last pair's outcome if we recorded one
        if outcome is not None and self.input_dim is not None:
            bucket = self._pairs_by_dim.get(self.input_dim, [])
            if bucket and bucket[-1].probe_id == probe.probe_id:
                bucket[-1].outcome = outcome

        # 8. Hand the outcome to BRAIN's retrograde pass
        try:
            confirmation_stats = self.mesh.record_turn_outcome(
                activated_vni_ids=activated_vni_ids,
                outcome=outcome,
                touched_synapse_keys=list(probe.synapse_keys),
            )
        except Exception as e:
            self.logger.warning(f"record_turn_outcome failed: {e}")
            confirmation_stats = None

        # 8b. Enqueue the new probe — it now waits for evidence from a
        #     later probe from the same src_ip. extras carries whatever
        #     the Deception Tier served for this probe (trap_type,
        #     honeytoken_id, fake_cve_id, ...). When the Deception Tier
        #     is not yet built, these are absent -> scorer returns None
        #     -> probe auto-expires after TTL.
        if self.pending is not None:
            try:
                if deception_plan is not None and deception_plan.trap_id is not None:
                    self.pending.enqueue(
                        probe_id=probe.probe_id,
                        src_ip=probe.src_ip,
                        timestamp=probe.timestamp,
                        trap_id=deception_plan.trap_id,
                        extras=dict(deception_plan.extras),
                    )
                else:
                    self.pending.enqueue(
                        probe_id=probe.probe_id,
                        src_ip=probe.src_ip,
                        timestamp=probe.timestamp,
                        trap_id=None,
                        extras={},
                    )
            except Exception as e:
                self.logger.warning(f"pending enqueue failed: {e}")

        # 9. Carry s_y forward as next turn's s_x
        self._last_s_y = s_y.copy()
        self._last_s_y_dim = s_y_dim
        self._last_probe_id = probe.probe_id

        obs = JEPAObservation(
            energy=energy,
            energy_variance=energy_variance,
            effective_rank=eff_rank,
            latent_dim=self.latent_dim,
            input_dim=self.input_dim or 0,
            collapse_flag=collapse,
            dim_mismatch=dim_mismatch,
        )
        self._last_observation = obs
        self._observation_by_probe[probe.probe_id] = obs
        if len(self._observation_by_probe) > 200:
            oldest = sorted(
                self._observation_by_probe.items(),
                key=lambda kv: kv[1].timestamp,
            )[:100]
            for k, _ in oldest:
                self._observation_by_probe.pop(k, None)

        self._calibration_counter += 1

        # 10. Periodic calibration
        calibrated = False
        if self.should_calibrate():
            try:
                hist = self.calibrate()
                calibrated = hist is not None
            except Exception as e:
                self.logger.warning(f"calibrate failed: {e}")

        elapsed = time.time() - start
        self.logger.info(
            "Probe ingested",
            probe_id=probe.probe_id,
            elapsed_ms=round(elapsed * 1000, 1),
            activated_vnis=len(activated_vni_ids),
            energy=round(energy, 4) if energy is not None else None,
            collapse=collapse,
            calibrated=calibrated,
        )

        return TurnResult(
            probe_id=probe.probe_id,
            activated_vnis=activated_vni_ids,
            touched_synapses=list(probe.synapse_keys),
            jepa_observation=obs,
            outcome=outcome,
            trap_id=deception_plan.trap_id if deception_plan else None,
            trap_type=deception_plan.trap_type if deception_plan else None,
            confirmation_stats=confirmation_stats,
            calibrated=calibrated,
        )

    # ── Threat Intel Ingestion (Phase 2: Passive Reconnaissance) ─────
    async def ingest_threat_intel(
        self,
        threat_signature: Dict[str, Any],
        severity: str = "medium",
    ) -> Dict[str, Any]:
        """
        Preemptive calibration: Ingest external threat intel to adjust 
        defensive thresholds BEFORE the attack arrives.
        
        This does NOT trigger a real mesh.refine or record a real outcome.
        It purely adjusts the AdaptiveParameters to make the perimeter 
        more sensitive to the incoming threat pattern.
        
        Args:
            threat_signature: Dict describing the threat pattern. Expected keys:
                - name: str (human-readable threat name)
                - synthetic_probe: Optional[Dict] (AttackerProbe fields to simulate)
                - recommended_trap: Optional[str] (trap type to boost)
                - energy_threshold_adjustment: Optional[float] (multiplier, e.g. 0.8 = tighten)
            severity: "low", "medium", "high", "critical"
        
        Returns:
            Dict with calibration results and new threshold values.
        """
        self.logger.info(
            "Threat intel received",
            name=threat_signature.get("name", "unknown"),
            severity=severity,
        )
        
        # 1. Adjust Energy Threshold (be more sensitive to out-of-distribution inputs)
        # If severity is high/critical, we lower the threshold so smaller anomalies trigger flags
        if severity in ("high", "critical"):
            current_threshold = self._jepa_energy_threshold_param.value or 1.0
            adjustment = threat_signature.get("energy_threshold_adjustment", 0.8)
            new_threshold = current_threshold * adjustment
            # Observe a "bad" outcome to push the threshold down
            self._jepa_energy_threshold_param.observe(value=new_threshold, outcome=0.2)
            self.logger.info(
                "Energy threshold tightened",
                old=round(current_threshold, 4),
                new=round(new_threshold, 4),
            )
        
        # 2. Increase Spawn Demand (reject near-duplicate attacker patterns more aggressively)
        # This forces BRAIN to maintain diversity, making swarm attacks less effective
        current_demand = self._spawn_demand_param.value or 0.3
        demand_boost = 0.2 if severity == "critical" else 0.1
        new_demand = min(0.8, current_demand + demand_boost)
        self._spawn_demand_param.observe(value=new_demand, outcome=0.8)
        # Sync to mesh so BRAIN's factory sees the updated demand
        if self.mesh is not None:
            self.mesh._spawn_demand_param = self._spawn_demand_param
        self.logger.info(
            "Spawn demand increased",
            old=round(current_demand, 4),
            new=round(new_demand, 4),
        )
        
        # 3. Pre-warm the Deception Planner
        # If the intel says this AOF is vulnerable to a specific trap, boost that trap's weight
        if self.planner is not None:
            recommended_trap = threat_signature.get("recommended_trap")
            if recommended_trap:
                # Fake a "successful" outcome for this trap to boost its efficacy weight
                self.planner.observe_outcome(recommended_trap, 0.9)
                self.logger.info(
                    "Deception planner pre-warmed",
                    trap_type=recommended_trap,
                )
        
        # 4. (Optional) Generate and ingest a Synthetic Probe
        # This forces the JEPA core to "see" the pattern and adjust its latent space
        # Mark it as synthetic so it doesn't pollute real attacker statistics
        synthetic_probe_result = None
        if threat_signature.get("synthetic_probe"):
            try:
                from src.parser import AttackerProbe
                synthetic_probe = AttackerProbe(**threat_signature["synthetic_probe"])
                # Run it through the normal pipeline
                # Note: This is async, so we await it
                synthetic_probe_result = await self.ingest_probe(synthetic_probe)
                self.logger.info(
                    "Synthetic probe ingested",
                    probe_id=synthetic_probe.probe_id,
                )
            except Exception as e:
                self.logger.warning(f"Synthetic probe ingestion failed: {e}")
        
        # 5. Save state so the new thresholds persist
        self.save_state()
        
        return {
            "status": "calibrated",
            "threat_name": threat_signature.get("name"),
            "severity": severity,
            "new_energy_threshold": self._jepa_energy_threshold_param.value,
            "new_spawn_demand": self._spawn_demand_param.value,
            "synthetic_probe_ingested": synthetic_probe_result is not None,
        }
        
    # ── Threat Intel Ingestion (Phase 2: Passive Reconnaissance) ─────
    async def ingest_threat_intel(
        self,
        threat_signature: Dict[str, Any],
        severity: str = "medium",
    ) -> Dict[str, Any]:
        """
        Preemptive calibration: Ingest external threat intel to adjust
        defensive thresholds BEFORE the attack arrives.
    
        This does NOT trigger a real mesh.refine or record a real outcome.
        It purely adjusts the AdaptiveParameters to make the perimeter
        more sensitive to the incoming threat pattern.
    
        Args:
            threat_signature: Dict describing the threat pattern. Expected keys:
                - name: str (human-readable threat name)
                - synthetic_probe: Optional[Dict] (AttackerProbe fields to simulate)
                - recommended_trap: Optional[str] (trap type to boost)
                - energy_threshold_adjustment: Optional[float] (multiplier, e.g. 0.8)
            severity: "low", "medium", "high", "critical"
    
        Returns:
            Dict with calibration results and new threshold values.
        """
        self.logger.info(
            "Threat intel received",
            name=threat_signature.get("name", "unknown"),
            severity=severity,
        )
    
        result = {
            "status": "calibrated",
            "threat_name": threat_signature.get("name"),
            "severity": severity,
            "energy_threshold_adjusted": False,
            "spawn_demand_adjusted": False,
            "planner_prewarmed": False,
            "synthetic_probe_ingested": False,
        }
    
        # ── 1. Adjust Energy Threshold ──
        # High/critical severity → tighten threshold so smaller anomalies trigger flags
        if severity in ("high", "critical"):
            try:
                current_threshold = self._jepa_energy_threshold_param.value or 1.0
                adjustment = float(threat_signature.get("energy_threshold_adjustment", 0.8))
                new_threshold = max(0.01, current_threshold * adjustment)
                # Observe a "bad" outcome to push the threshold down
                self._jepa_energy_threshold_param.observe(value=new_threshold, outcome=0.2)
                result["energy_threshold_adjusted"] = True
                result["new_energy_threshold"] = self._jepa_energy_threshold_param.value
                self.logger.info(
                    "Energy threshold tightened",
                    old=round(current_threshold, 4),
                    new=round(new_threshold, 4),
                )
            except Exception as e:
                self.logger.warning(f"Energy threshold adjustment failed: {e}")
    
        # ── 2. Increase Spawn Demand ──
        # Force BRAIN to maintain diversity, making swarm attacks less effective
        try:
            current_demand = float(self._spawn_demand_param.value or 0.3)
            demand_boost = 0.2 if severity == "critical" else 0.1
            new_demand = min(0.8, current_demand + demand_boost)
            self._spawn_demand_param.observe(value=new_demand, outcome=0.8)
            # Sync to mesh so BRAIN's factory sees the updated demand
            if self.mesh is not None:
                self.mesh._spawn_demand_param = self._spawn_demand_param
            result["spawn_demand_adjusted"] = True
            result["new_spawn_demand"] = self._spawn_demand_param.value
            self.logger.info(
                "Spawn demand increased",
                old=round(current_demand, 4),
                new=round(new_demand, 4),
            )
        except Exception as e:
            self.logger.warning(f"Spawn demand adjustment failed: {e}")
    
        # ── 3. Pre-warm the Deception Planner ──
        # If intel recommends a specific trap, boost its efficacy weight
        if self.planner is not None:
            recommended_trap = threat_signature.get("recommended_trap")
            if recommended_trap:
                try:
                    # Fake a "successful" outcome to boost efficacy weight
                    self.planner.observe_outcome(recommended_trap, 0.9)
                    result["planner_prewarmed"] = True
                    result["prewarmed_trap"] = recommended_trap
                    self.logger.info(
                        "Deception planner pre-warmed",
                        trap_type=recommended_trap,
                    )
                except Exception as e:
                    self.logger.warning(f"Planner pre-warming failed: {e}")
    
        # ── 4. (Optional) Ingest Synthetic Probe ──
        # Forces JEPA to "see" the pattern and adjust its latent space
        if threat_signature.get("synthetic_probe"):
            try:
                synthetic_probe = AttackerProbe(**threat_signature["synthetic_probe"])
                synthetic_result = await self.ingest_probe(synthetic_probe)
                result["synthetic_probe_ingested"] = True
                result["synthetic_probe_id"] = synthetic_probe.probe_id
                self.logger.info(
                    "Synthetic probe ingested",
                    probe_id=synthetic_probe.probe_id,
                )
            except Exception as e:
                self.logger.warning(f"Synthetic probe ingestion failed: {e}")
    
        # ── 5. Persist state ──
        try:
            self.save_state()
        except Exception as e:
            self.logger.warning(f"State save after threat intel failed: {e}")
    
        return result

    # ── Pair history ─────────────────────────────────────────────────
    def _append_pair(self, pair: JEPAPair, probe: AttackerProbe, 
                     trap_id: Optional[str] = None, session_id: Optional[str] = None) -> None:
        """Store a training pair via the PairStore protocol."""
        stored = StoredPair.from_jepa_pair(
            pair=pair,
            probe_id=probe.probe_id,
            timestamp=probe.timestamp,
            outcome=None,  # filled after outcome_fn runs
            trap_id=trap_id,
            session_id=session_id,
            src_ip=probe.src_ip,
        )
        self._pair_store.append(stored)

    # ── Calibration ──────────────────────────────────────────────────

    def should_calibrate(self) -> bool:
        interval = self._calibration_interval_param.value
        if interval is None:
            interval = 50.0
        return self._calibration_counter >= int(interval)

    def calibrate(self, epochs: int = 30, lr: float = 1e-3) -> Optional[Dict[str, Any]]:
        """Periodic re-forge. Trains the JEPA core on accumulated pairs."""
        if not JEPA_AVAILABLE or self.jepa is None or self.input_dim is None:
            return None
        
        # Use PairStore instead of in-memory
        stored_pairs = self._pair_store.batch(self.input_dim, n=1000)  # sample up to 1000
        if len(stored_pairs) < 10:
            self.logger.info("Not enough pairs to calibrate", have=len(stored_pairs), need=10)
            return None
        
        # Convert to JEPAPair format
        pairs = [sp.to_jepa_pair() for sp in stored_pairs]
        
        s_x = torch.from_numpy(np.stack([p.s_x for p in pairs])).float()
        s_y = torch.from_numpy(np.stack([p.s_y for p in pairs])).float()
        z = torch.from_numpy(np.stack([p.z for p in pairs])).float() if pairs[0].z.size > 0 else None
    
        opt = torch.optim.AdamW(self.jepa.parameters(), lr=lr)
        history = {"energy": [], "sigreg": [], "sadl": [], "loss": []}

        for epoch in range(epochs):
            opt.zero_grad()
            out = self.jepa(s_x, s_y, z, include_sigreg=True, include_sadl=True)
            out.loss.backward()
            opt.step()
            self.jepa.ema_step((epoch + 1) / epochs)
            history["energy"].append(float(out.energy.item()))
            history["sigreg"].append(float(out.sigreg.item()) if out.sigreg is not None else 0.0)
            history["sadl"].append(float(out.sadl.item()) if out.sadl is not None else 0.0)
            history["loss"].append(float(out.loss.item()))

        self._calibration_counter = 0
        self.logger.info(
            "JEPA calibrated",
            n_pairs=len(pairs),
            final_energy=history["energy"][-1],
            final_sigreg=history["sigreg"][-1],
            final_sadl=history["sadl"][-1],
        )
        return history

    # ── State persistence ────────────────────────────────────────────

    def _state_path(self) -> str:
        return os.path.join(self.state_dir, "jepa_model.pt")

    def save_state(self) -> None:
        if self.jepa is None:
            return
        try:
            torch.save(
                {
                    "input_dim": self.input_dim,
                    "latent_dim": self.latent_dim,
                    "state_dict": self.jepa.state_dict(),
                    "adaptive": {
                        "jepa_energy": self._jepa_energy_param.to_dict(),
                        "jepa_energy_threshold": self._jepa_energy_threshold_param.to_dict(),
                        "jepa_collapse_threshold": self._jepa_collapse_threshold_param.to_dict(),
                        "jepa_calibration_interval": self._calibration_interval_param.to_dict(),
                        "spawn_demand": self._spawn_demand_param.to_dict(),
                    },
                },
                self._state_path(),
            )
            self.logger.info("JEPA state saved", path=self._state_path())
        except Exception as e:
            self.logger.warning(f"JEPA state save failed: {e}")

    def _load_state(self) -> bool:
        if not JEPA_AVAILABLE:
            return False
        path = self._state_path()
        if not os.path.exists(path):
            return False
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
            self._construct_jepa(data["input_dim"])
            self.jepa.load_state_dict(data["state_dict"])
            adaptive = data.get("adaptive", {})
            if "jepa_energy" in adaptive:
                self._jepa_energy_param.load_from_dict(adaptive["jepa_energy"])
            if "jepa_energy_threshold" in adaptive:
                self._jepa_energy_threshold_param.load_from_dict(adaptive["jepa_energy_threshold"])
            if "jepa_collapse_threshold" in adaptive:
                self._jepa_collapse_threshold_param.load_from_dict(adaptive["jepa_collapse_threshold"])
            if "jepa_calibration_interval" in adaptive:
                self._calibration_interval_param.load_from_dict(adaptive["jepa_calibration_interval"])
            if "spawn_demand" in adaptive:
                self._spawn_demand_param.load_from_dict(adaptive["spawn_demand"])    
            self.logger.info("JEPA state loaded", input_dim=self.input_dim)
            return True
        except Exception as e:
            self.logger.warning(f"JEPA state load failed: {e}")
            return False

    # ── Diagnostics ──────────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        return {
            "jepa_available": JEPA_AVAILABLE,
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "n_pairs_by_dim": {d: len(v) for d, v in self._pairs_by_dim.items()},
            "recent_energies": len(self._recent_energies),
            "calibration_counter": self._calibration_counter,
            "last_observation": (
                {
                    "energy": self._last_observation.energy,
                    "energy_variance": self._last_observation.energy_variance,
                    "effective_rank": self._last_observation.effective_rank,
                    "collapse_flag": self._last_observation.collapse_flag,
                    "dim_mismatch": self._last_observation.dim_mismatch,
                }
                if self._last_observation else None
            ),
            "adaptive": {
                "jepa_energy": self._jepa_energy_param.value,
                "jepa_energy_threshold": self._jepa_energy_threshold_param.value,
                "jepa_collapse_threshold": self._jepa_collapse_threshold_param.value,
                "spawn_demand": self._spawn_demand_param.value,
            },
            "pending_queue": self.pending.stats() if self.pending is not None else None, 
            "drift_detector": self._drift_detector.stats(),           
        }
