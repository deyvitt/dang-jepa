markdown
# DANG-JEPA

> **BRAIN is proprietary.** DANG is the open-source orchestration layer;
> the BRAIN SDK (VNI graph, Hebbian plasticity, AdaptiveParameter) is a
> private, licensed component developed and maintained by
> **Wildnerve AI PLT**. This repository does **not** include BRAIN, and
> `from brain.core.mesh import TreeRootMesh` will fail on a fresh clone
> unless you have obtained BRAIN separately.
>
> **To obtain BRAIN or a licence for the full DANG pipeline, contact
> Wildnerve AI PLT.**
>
> Without BRAIN, this repository is still runnable: the JEPA core, the
> parser, the pending-outcome queue, the evidence scorer, and the
> deception planner all work standalone (see **Running without BRAIN**
> below). The BRAIN-dependent path — the full `DANGBridge` turn loop
> against a live VNI graph — requires the licensed SDK.

Standalone DANG (Decentralized ARTEX Nullifier Guard) defensive system.
Built on BRAIN (soft, emergent, dimension-agnostic VNI graph) + JEPA
(deterministic, fixed-latent next-probe predictor). Predicts the embedding
of an attacker's next probe from the current session context, graded against
the actual next-step embedding. No raw-data reconstruction. Latent-space only.

## For developers

This repository is the **open, auditable orchestration layer** of DANG.
It contains:

- the JEPA prediction core (pure PyTorch, no external dependencies);
- the attacker-probe parser (regex + signature-based, no LLM required);
- the delayed-outcome machinery (queue, TTL, evidence scoring);
- the deception planner (per-trap efficacy weight updates);
- the deception engine (trap selection + extras generation);
- the standalone `DANGBridge` orchestrator that ties them together.

It does **not** contain:

- the BRAIN SDK — VNI graph, Hebbian plasticity, `AdaptiveParameter`
  machinery. This is proprietary, maintained by Wildnerve AI PLT, and
  provided separately.
- the LLM semantic layer — the optional in-loop semantic classifier
  (whitepaper §6.2). This is a deployment-time component, not part of
  the public repo.
- the injection layer — the HTTP proxy / decoy service / tarpit that
  consumes a `DeceptionPlan` and emits the deception on the defender's
  estate. Separate future module.

The boundary is intentional. The public repo is fully auditable: every
line of orchestration, prediction, parsing, and deception planning is
here. The proprietary substrate is the VNI graph and its plasticity
machinery. Nothing else is hidden.

## Why this exists

DANG nullifies ARTEX-class agentic offensive frameworks by poisoning the
world model the attacker builds from probing the defender's estate. The JEPA
layer provides three signals to BRAIN:

- next-probe prediction embedding (for trap pre-positioning)
- prediction error / energy (for spawn logic and novelty detection)
- collapse flag (for pausing JEPA-driven decisions when embeddings degenerate)

The DANG system is standalone — it does NOT use pumpbrain.py, Qwen,
ProjectionBridge, RNSI, or the conversation DB. BRAIN is the shared substrate;
BRAIN's own soul.py observes DANG's mesh writes out-of-band (no inline
coupling).

## Status

Stage J1 — full pipeline wired. All modules exist and are integrated:

- JEPA core (encoder, predictor, SIGReg, energy, calibration)
- DANGBridge (standalone orchestrator: BRAIN + JEPA + turn loop)
- Parser (raw HTTP log → AttackerProbe)
- Pending outcome queue (delayed outcome signal + TTL)
- Evidence scorer (trap-fired / tarpit / suspicion matching)
- Deception planner (per-trap efficacy weights on the mesh)
- Deception engine (trap-serving: honeytoken, tarpit, decoy, cycle induction)

Not yet wired: the learned tactic selector (DeceptionPlanner weights feeding
back into DeceptionEngine._select_trap_type — currently a rotation), and the
real injection layer (the mock DeceptionPlan is returned, not emitted).

## Layout

    src/encoder.py            Context encoder f_theta + EMA target encoder
    src/predictor.py          Predictor g_phi ([s_x; z] -> s_hat_y)
    src/sigreg.py             SIGReg anti-collapse loss
    src/jepa.py               JEPA core: predict, energy, loss
    src/data.py               (s_x, s_y) pair dataset + synthetic generator
    src/train.py              Calibration loop (baseline + train modes)
    src/parser.py             Raw HTTP log -> AttackerProbe
    src/probe_encoder.py      LearnedProbeEncoder (Phase 1: embed + mean-pool)
    src/dangbridge.py         DANGBridge — standalone DANG orchestrator
    src/pending_outcomes.py   PendingOutcomeQueue + ScopeGate Protocol
    src/evidence_scorer.py    score_evidence(new_probe, record)
    src/deception_planner.py  DeceptionPlanner — per-trap efficacy weights
    src/deception_engine.py   DeceptionEngine — trap serving + extras
    src/brain_interface.py    MeshProtocol + AdaptiveParameterProtocol
                              (contract for the proprietary BRAIN SDK)
    tests/                    Identity baseline + SIGReg + smoke tests
    configs/                  YAML configs
    runs/                     Logs, checkpoints
    dang_state/               JEPA state persistence (jepa_model.pt)

## Install

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Running without BRAIN

If you do not have a BRAIN licence, you can still run:

- **The JEPA core** — `src/encoder.py`, `src/predictor.py`, `src/sigreg.py`,
  `src/jepa.py`, `src/data.py`, `src/train.py`. Standalone. Runs on
  synthetic data. Verifies the energy-vs-identity-baseline check.
- **The parser** — `src/parser.py`. Deterministic raw HTTP log →
  `AttackerProbe`. No BRAIN dependency.
- **The pending-outcome queue** — `src/pending_outcomes.py`. Includes the
  `ScopeGate` Protocol; implement your own gate or use `AlwaysTrueGate` /
  `AlwaysFalseGate`.
- **The evidence scorer** — `src/evidence_scorer.py`. Pure function;
  no BRAIN dependency.
- **The deception planner** — `src/deception_planner.py`. Works on a
  mesh object; if you do not have BRAIN, pass a mock mesh that
  implements `_trap_efficacy_params: Dict[str, AdaptiveParameter]`
  (see `src/brain_interface.py` for the Protocol).

What does **not** work without BRAIN:

- **`DANGBridge`** — the full turn loop (`mesh.refine(...)`,
  `mesh.record_turn_outcome(...)`) requires a `TreeRootMesh` instance
  from the BRAIN SDK. Constructing `DANGBridge()` with `mesh=None`
  raises `RuntimeError` with a message pointing back here.
- **The VNI graph** — `mesh.vnis`, `vni.semantic_embedding`, the
  retrograde confirmation pass. All live in BRAIN.

If you want to run the full pipeline, implement a mock mesh against
`src/brain_interface.py`'s `MeshProtocol` — the bridge will accept it.
Or contact Wildnerve AI PLT for the BRAIN SDK.

## Run

### 1. JEPA core — verify the foundation (no BRAIN needed)

    # Identity baseline (no training) — establishes the energy threshold
    python -m src.train --config configs/jepa_base.yaml --mode baseline

    # Train encoder + predictor with SIGReg
    python -m src.train --config configs/jepa_base.yaml --mode train

    # Tests
    pytest tests/

### 2. DANGBridge — the full pipeline (requires BRAIN)

    python - <<'EOF'
    import asyncio
    from src.dangbridge import DANGBridge
    from src.parser import AttackerProbe

    async def main():
        dang = DANGBridge()
        for i in range(10):
            probe = AttackerProbe(
                probe_id=f"p{i}", timestamp=float(i), src_ip="10.0.0.1",
                target_asset="/login",
                features={
                    "tool_class": "sqli_exploit",
                    "is_attacker_suspected": True,
                    "inter_probe_delay_ms": 1000,
                    "concurrency_level": 1,
                    "prior_action_class": "dir_enum",
                    "session_duration_sec": i,
                },
                synapse_keys=[("10.0.0.1", "/login")],
            )
            r = await dang.ingest_probe(probe)
            print(probe.probe_id, "energy:", r.jepa_observation.energy if r.jepa_observation else None,
                  "trap:", r.trap_type)
        print("planner weights:", dang.planner.get_weights())
        print("stats:", dang.stats())
    asyncio.run(main())
    EOF

## Acceptance criteria (Stage J1)

- Identity baseline energy is measurable and logged.
- After calibration on synthetic sequence data, energy is **lower than**
  the identity baseline.
- Embedding variance stays non-zero across batches (SIGReg working).
- DANGBridge: first probe has energy=None; second probe has a float energy.
- Pending queue grows to N after N probes; resolves on evidence or TTL.
- Deception engine issues a DeceptionPlan with trap_id, trap_type, extras.
- Planner's per-trap weights move when outcomes are resolved.
- Mixed-dimension activated VNIs are refused (no truncation, no padding).
- No import of brain.soul; BRAIN soul.py observes mesh writes out-of-band.
- Without BRAIN: `import src.dangbridge` succeeds; `DANGBridge()` with
  `mesh=None` raises a clear `RuntimeError`; JEPA core, parser, queue,
  scorer all runnable standalone.

## Architecture

### The hybridity

BRAIN is soft and emergent. JEPA is deterministic and fixed. The bridge is
strict and the signal is legible.

| | BRAIN | JEPA |
|---|---|---|
| Nature | VNI graph, Hebbian, AdaptiveParameter | Fixed-latent predictor |
| Dimension | Agnostic (5120 for Qwen, 256 for probe encoder, ...) | Fixed at construction |
| Learning | Local plasticity, retrograde confirmation | Periodic calibration |
| Role | Soft adaptive half | Deterministic skull |

The pumpbrain↔Qwen hybridity pattern (soft BRAIN nudges rigid LLM via input)
maps to BRAIN↔JEPA: BRAIN changes JEPA's conditioning (z, admission, trust
weight), not its weights. JEPA's training is a periodic calibration event,
not a per-turn backprop.

### The turn loop (DANGBridge.ingest_probe)

    0. resolve_by_src_ip(src_ip, make_score_fn(probe))   # delayed evidence
    1. encode probe.features → vector
    2. mesh.refine(vector) → activated_vnis, touched_synapses
    2.5 deception.apply_deception(probe) → DeceptionPlan
    3. pin vni.semantic_embedding = vector
    4. build s_y = mean-pool(activated_vnis' semantic_embedding)
    5. build z = FNV hash(probe.synapse_keys)
    6. if previous s_y of same dim: compute JEPA energy
    7. teach AdaptiveParameters if outcome is not None
    8. mesh.record_turn_outcome(activated_vnis, outcome, synapse_keys)
    8b. pending.enqueue(probe_id, src_ip, trap_id, extras=deception_plan.extras)
    9. carry s_y forward as next turn's s_x
    10. if should_calibrate(): calibrate()

### The delayed outcome loop

    probe A → DeceptionPlan(extras={trap_type, honeytoken_id}) → enqueued
    probe B (same src_ip) → resolve_by_src_ip → score_evidence(B, A)
      ├─ honeytoken_id in B.payload_signature → 1.0 (trap fired)
      ├─ delay_ms > 5000 or session_dur > 60  → 0.7 (tarpit engaged)
      ├─ fake_cve_id in B.payload_signature   → 1.0 (decoy fired)
      ├─ delay_ms < 100                       → 0.3 (suspicion)
      └─ no match                             → None (leave pending, TTL)
    → _on_outcome_resolved(probe_id, score, record)
      ├─ planner.observe_outcome(trap_type, score)   # ALL non-None
      └─ jepa_energy_param.observe(energy, score)    # only score >= 0.5
    → mesh._trap_efficacy_params[trap_type] updated

### The three boundaries

1. **Dimension boundary** — BRAIN is dimension-agnostic; JEPA is fixed.
   DANGBridge is the only module that knows about both. Mixed-dimension
   pairs are refused (return None), never truncated or padded.

2. **Training boundary** — JEPA trains in periodic calibration windows, not
   per-turn. At inference JEPA is deterministic. BRAIN's AdaptiveParameter
   learns continuously from outcomes.

3. **soul.py boundary** — DANGBridge never imports brain.soul. The shared
   surface is TreeRootMesh. BRAIN's soul.py observes mesh writes out-of-band
   as part of its normal attractor modeling. DeceptionPlanner is DANG's
   inline tactic selector, NOT BRAIN's metacognitive daemon.

## What this is NOT

- Not a pumpbrain replacement. DANG is a separate defensive agent.
- Not a generative model. JEPA predicts embeddings, not raw data.
- Not trained on real attacker data yet. Synthetic probes verify the code path.
- Not the full Deception Tier. The injection layer (HTTP proxy / decoy
  service / tarpit) that consumes DeceptionPlan is a separate future module.

## Licence

The DANG orchestration layer in this repository is licensed under the
Mozilla Public License 2.0 (MPL-2.0). The BRAIN SDK is proprietary and is
**not** covered by this licence — it is provided separately by Wildnerve
AI PLT under its own terms.

## Contact

- **BRAIN SDK, full-pipeline licence, commercial deployment:** Wildnerve AI PLT
- **Bug reports, public-layer issues:** open an issue on this repository

## Next

- Wire DeceptionPlanner's learned weights into DeceptionEngine._select_trap_type
  (replace the rotation with weighted selection).
- Build the injection layer that consumes DeceptionPlan and emits the decoy /
  tarpit / honeytoken on the estate.
- Replace DefaultProbeEncoder with LearnedProbeEncoder (Phase 1: embed +
  mean-pool) — already written in probe_encoder.py, needs wiring into DANGBridge.
- Phase 2: upgrade LearnedProbeEncoder to a GRU / 1-layer Transformer over the
  probe window.
- Replace the hardcoded evidence thresholds (delay_ms > 5000, session_dur > 60,
  delay_ms < 100) with AdaptiveParameters learned from outcome data.
- The Concept_Aggregator.py module — data-gated on pattern corpus density.
- soul_planner.py was renamed to deception_planner.py (stale name from the
  abandoned JEPA-hosted-in-soul design). Update the trigger registry in
  How-to-Integrate-JEPA.md §17.
