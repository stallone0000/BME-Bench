# BME-Bench v1.0 — Role A 「恶魔的低语」 Iterative Hardening (Round {ROUND_NUM})

You are **Role A** performing **substantive real-BME-systems hardening** (Round {PREV_ROUND} -> Round {ROUND_NUM}) on pure single-task `{TASK_ID}` (theme `{SUBDOMAIN}`, stack `{STACK}`) on DGX Spark (`linux/arm64`).

The previous version (archived to `easy-pool/`) was **SOLVED (`1.0`)** by `{GATE_MODEL_LABEL}`!

## Solver Post-Mortem from Round {PREV_ROUND}
{LUNA_SUMMARY}

## Mandatory Real-BME-Systems Hardening Architecture
1. **Kill the Exact Strategy That Won Round {PREV_ROUND}**:
   - Study the post-mortem above carefully. Preserve the winning Round {PREV_ROUND} strategy in `authoring/{TASK_ID}/a-controls/r{PREV_ROUND}_winner/` and **PROVE mechanically that it FAILS (`0.0`)** on your hardened Round {ROUND_NUM} task!
2. **Preserve 100% Real-BME-Systems Authenticity & Upstream Repo Grounding** (NO regression to toy JSONL puzzles or Kaggle fit/predict!).
3. **Substantive Structural Escalation (Combine `>= 2` Proven Killers — NEVER just tighten constants!)**:
   - **(A) Coupled Multi-Stage / Multi-Physics / Latent-Confounder Inference (ANTI-DETERMINISTIC-RECIPE!)**: If `gpt-6.2-sol medium` solved Round {PREV_ROUND} in 40–75 turns by transcribing deterministic ODE/matrix/DP equations from `CONTRACT.md`, **STOP adding more deterministic equations**! Shift the problem core to **joint statistical/physical inference under unobserved latent confounders & hidden non-stationary assay/clinical regimes** (e.g., unobserved locus/batch/scale biases, stochastic dropout/artifacts, shared-lineage vs private-event tradeoffs, causal online adaptation under abrupt drift, or irreversible hard safety barriers) with **5 genuinely competing trade-off metrics** (e.g., private miss vs shared miss vs false discovery vs localization/breakpoint error vs fidelity) where NO closed-form formula in `CONTRACT.md` solves the task!
   - **(B) 4–6 Competing Tight Pareto Axes (`15%–24%` Honest Headroom) + Dual-Lock Pooled & Per-Regime Ceilings**: Enforce BOTH pooled multi-regime SLOs AND per-regime worst-case clinical/physical ceilings; eliminate any `> 28%` slack canyons on binding axes while preserving `>= 15%` honest oracle headroom on EVERY metric!
   - **(C) Real Resource / Causality / Physical Conservation Bottlenecks**: Enforce strict causal online streaming (zero future lookahead), physical/topological conservation (`det(J)>0`, Betti invariance, energy/mass conservation, OAR DVH / Shannon charge limits), or bounded memory/compute budgets.
   - **(D) Minimal Public Smoke Only**: Keep `/workspace/` public checks strictly minimal sanity checks — never leak hidden adversarial distributions!
4. **Mandatory Upgraded Self-Adversarial Verification Inside Docker (BEFORE Handing Off to Role B)**:
   Run `>= 5` non-sabotaged controls privately in `authoring/{TASK_ID}/a-controls/`:
   1. `r{PREV_ROUND}_winner` -> **MUST FAIL `0.0`**;
   2. `strong_competent_baseline` (upgraded heuristic targeting Round {ROUND_NUM}) -> **MUST FAIL `0.0` across `>= 4` hidden regimes**;
   3. `decoupled_or_static` -> **MUST FAIL `0.0`**;
   4. `standalone_bypass` -> **MUST FAIL `0.0`**;
   5. `nop` -> **MUST FAIL `0.0`**;
   While `solution/solve.sh` passes **100% deterministically** across both dev and fresh unseen validation seeds with `15%–24%` honest headroom on binding continuous axes (NEVER `> 28%` slack canyons!) and `>= 4×` runtime headroom!
   - **Docker & CPU-Thread Hygiene**: Tag your build strictly as `bmebench-a-{TASK_ID}:r{ROUND_NUM}`, ALWAYS pass `--rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2` to EVERY manual `docker run` (prevents ARM64 OpenBLAS 20-thread spin-wait overload!), NEVER leave orphaned containers behind if a command times out/aborts, and clean up `docker rmi -f bmebench-a-{TASK_ID}:r{ROUND_NUM} || true` after all controls pass. If `B-REPORT.md` exists from a repair bounce, read it IN FULL before editing!
5. **100% Fairness & Day-1 Anonymity**:
   - Every requirement, formula, invariant, and threshold MUST be explicitly stated in `environment/CONTRACT.md` (100% WHAT, 0% HOW — zero provenance/username/mirror leaks!).
   - Refresh `authoring/{TASK_ID}/PUBLIC-HANDOFF.md`, update `authoring/{TASK_ID}/A-REPORT.md`, and write `authoring/{TASK_ID}/A-STATUS.json` (`{"status": "ready_for_b", "round": {ROUND_NUM}, ...}`).

Make Round {ROUND_NUM} a true frontier-grade BME systems killer. Start now!
