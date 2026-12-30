# Role C Final Gate Adjudication Report — `bme-138-ieeetnsre-eeg2gait-a-hierarchical`

- **Task ID**: `bme-138-ieeetnsre-eeg2gait-a-hierarchical`
- **Subdomain / Stack**: `T07_NRE` / `neuro-signal` (`gpus = 0`, CPU-only, 2 CPUs, 4096 MB)
- **Final Decision**: **`finalized`** (`sol62-medium-unsolved-0of1`, Round 2)
- **Quality Score**: **`97 / 100`**
- **Verified UTC**: `2026-12-30T03:30:12Z`

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Difficulty Gate Adjudication

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-138-ieeetnsre-eeg2ga-r2-a1-1798599945/bme-138-ieeetnsre-eeg2gait-a-hie__sdtgAMy`
- **Execution Validity**: **PASS (100% valid execution)**
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `agent = codex 0.180.0 (openai/gpt-6.2-sol, reasoning_effort=medium, web_search=disabled)`, `elapsed_sec = 1351.04 s` (timeout `3600 s`), `turns = 127`, `command_executions = 102` (`51` completed bash commands), `reasoning_output_tokens = 20,916`, `n_output_tokens = 51,856`.
  - `agent/codex.txt`: **0** Harbor/Docker/proxy/API/rate-limit errors. The solver read `CONTRACT.md`, `graph.py`, `trajectory.py`, and `smoke.py`, built full-bout synthetic stress tests, iteratively engineered and tuned both causal stages, passed `smoke.py`, and submitted clean, strictly causal, biomechanically safe implementations.
- **Verifier Outcome (`109 / 110` passed, `1` failed, `reward = 0.0`, `103.63 s`, `1067.8 MiB` peak RSS)**:
  - Passed: `submission_integrity` (`3/3`), `edge_and_resource_bounds` (`5/5`), `biomechanical_safety` (`12/12`), `strict_causality` (`12/12`, exact `0.000e+00` perturbation & truncation error), `paired_compound_regimes` (`18/18`), `full_compound_and_pooled` (`12/12`), and `47/48` `single_mechanism_regimes`.
  - Failed: **`impedance_degradation__worst_1s_angle`** — **`1.7629° > 1.3800°`** (`+27.7%` above the single-mechanism ceiling).
- **Root-Cause Fairness Check (Genuine BME Complexity vs. Task Bug)**:
  - `tests/hidden_sim.py` (`impedance_degradation`: 3 overlapping zones of 7–9 electrodes, durations `3.8–6.8 s`, step gains `0.14–0.62`, smooth drift `g_min ∈ [0.30, 0.60]`, noise `m ∈ [1.38, 3.25]`) adheres strictly to `environment/CONTRACT.md` (`3.6–7.0 s`, `g ∈ [0.12, 0.65]`, `g_min ∈ [0.30, 0.62]`, `m ∈ [1.35, 3.35]`).
  - The oracle achieves **`0.590°`** on `impedance_degradation__worst_1s_angle` (`57.2%` headroom below `1.38°`) and `9.82 °/s` on `impedance_degradation__velocity` (`40.8%` headroom below `16.60 °/s`).
  - By contrast, `gpt-6.2-sol medium` exhibits `2.99×` higher transient error (`1.7629°`) on `impedance_degradation` (and near-ceiling `16.3030 <= 16.6000 °/s` velocity, `1.3532 <= 1.3800°` on `nominal_sway__worst_1s_angle` vs oracle `0.512°`, and `1.1088 <= 1.1400°` on `pooled__worst_1s_angle` vs oracle `0.756°`), while riding directly against its Stage 2 acceleration (`9799.9999 <= 9800 °/s²`) and jerk (`239999.99 <= 240000 °/s³`) safety rails.
  - This confirms a genuine biomedical signal-processing and causal-control failure mode (online multi-level/drifting electrode-skin impedance tracking coupled with peaked-latency non-minimum-phase causal sensor-graph inversion under 3rd-order biomechanical safety constraints), with **zero** task bugs or hidden traps.

---

## 2. Absolute Final Gate — Full-Text 2025–2026 Paper, Official Repo & Day-1 Anonymity

| Gate Check | Status | Verified Evidence |
|---|---|---|
| `paper.txt` (`>= 14,000` chars) | PASS | `81,054` bytes (`authoring/.../paper.txt`). |
| `paper.pdf` | PASS | `1,643,193` bytes, valid `%PDF-1.7` header. |
| `upstream-repo/` pinned SHA | PASS | `git rev-parse HEAD` = `f07fce0550c4f69e18fd0138fac91e6a89a00372` (matches `seed_spec.json` and `PROVENANCE.md`). |
| `PROVENANCE.md` (2025/2026 venue + Section ↔ File map) | PASS | IEEE TNSRE vol. 34, pp. 441–454 (`pub_year: 2025`, DOI `10.1109/TNSRE.2025.3647101`, arXiv:2504.03757v2 12 Feb 2026) with explicit Section III–VI ↔ upstream file/line mapping. |
| Zero provenance & anonymity leaks in `tasks/.../` | PASS | Automated regex & filesystem scan across all files under `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/` returned **0 hits** (no titles, authors, venues, DOIs, URLs, local usernames, hostnames, `labdata`, `/data/shared`, domestic mirrors, symlinks, or bytecode). |
| Native Harbor oracle / nop baselines | PASS | `harbor_oracle_reward = 1.0` (`110/110`, `67.37 s`, min headroom `18.59%`), `harbor_nop_reward = 0.0` (`32/110`), all 8 adversarial controls fail `0.0`. |
| Docker hygiene | PASS | No leftover `bme-138*` verification images. |

---

## 3. Outputs Written

- `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/C-FINAL-DGX.json`
- `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/C-FINAL-REPORT.md`
