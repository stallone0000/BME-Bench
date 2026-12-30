# BME-Bench v1.0 Role B Independent Verification Report

**Task ID:** `bme-244-neurips-sctrilemma-balancing-ident`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu` (CPU offline execution, `cpus=2`, `memory_mb=4096`, `gpus=0`)  
**Status:** `ready_for_c`

---

## 1. Blind Pre-Check: Anonymity, Authenticity & Contract Audit

Performed strictly on agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to inspecting `solution/` or authoring artifacts:

- **Day-1 Anonymity & Zero Provenance Leaks:** Confirmed zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, shared paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and our hidden verifier `tests/**`. NPZ archive timestamps are normalized to `(1980, 1, 1, 0, 0, 0)`.
- **Container & Base Image:** `environment/Dockerfile` uses the authorized `bmebench-base-compbio-gpu:arm64` image, retains default `root` user (Harbor Codex compatible), and pins CPU thread env vars (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity:** Confirmed authentic single-cell cross-attention latent-token VAE (`PanelVAE` in `environment/panel/vae.py` with learnable `GeneEmbeddingNetwork`, multiplicative expression gating, 4 latent tokens × 24 dims, 2 SwiGLU cross-attention encoder blocks, mean representation pooling, `z_modulated` cross-attention decoder, softmax gene-fraction head + ZINB dispersion/ZI heads). The task directly evaluates the coupled representation-vs-reconstruction trilemma (Identity, State, Context, Expression, Condition Contrast) through the real frozen model architecture and zero-token-mean latent memory intervention `H`.
- **Contract Consistency:** `environment/CONTRACT.md` defines exact input/output types, block-to-`(donor, condition, sublibrary)` indexing, float32 model / float64 metric precision, inclusive ceilings with no hidden tie-breaks, and explicit physical measurement processes.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 mounts `tasks/bme-244-neurips-sctrilemma-balancing-ident/tests/` to `/tests/` inside the `main` container after agent exit and executes `/tests/test.sh` (no `tests/Dockerfile`).

Files in `tests/`:
- `tests/test.sh`: Configures 2-thread CPU caps, ensures `/logs/verifier`, cleans temporary workspace via `trap cleanup EXIT`, runs `timeout --kill-after=10 560 python3 /tests/run_eval.py`, and guarantees valid `results.json` and `reward.txt` (`0.0`) on crash/timeout/OOM.
- `tests/run_eval.py`: Evaluates **23 mandatory hidden checks** grouped across **7 hidden families**:

| Family | Checks | Scope & Enforcement |
|---|---:|---|
| `F01_integrity_and_antibypass` | 3 | SHA-256 verification of immutable `panel/{__init__.py,loss.py,modules.py,panel.npz,weights.npz}`, exact 20,907-byte signature prefix + AST check on `panel/vae.py`, isolated pristine verifier package (`_bme_verifier_panel`) separate from `/workspace/panel`, pre/post model state-digest & input-array immutability verification |
| `F02_boundary_and_determinism` | 2 | Smoke-shape boundary test (`B=4, N=8`, forced zeros in `standard`/`empty`, `tracer` at exact `[0.0, 0.65]` bounds) + call-order determinism replay (`R01_seed0` re-evaluated after all 36 cohorts, `max_dP, max_dH <= 1e-5`) |
| `F03_ambient_and_control_regimes` | 3 | `R01_balanced_reference`, `R02_heavy_ambient_soup`, `R10_sparse_empty_ambient_drift` (3 seeds each) |
| `F04_capture_and_exposure_regimes` | 3 | `R03_sparse_standards_probe_att`, `R04_confounded_exposure_cond`, `R11_sublibrary_condition_capture` (3 seeds each) |
| `F05_depth_dropout_overdispersion_regimes` | 3 | `R05_low_depth_variable_lib`, `R06_heavy_zi_dropout`, `R09_high_overdispersion_bursty` (3 seeds each) |
| `F06_biological_shift_and_multistress_regimes` | 3 | `R07_extreme_lineage_skew`, `R08_strong_donor_cond_programs`, `R12_coupled_multistress` (3 seeds each) |
| `F07_pooled_sla_and_resource_budget` | 6 | 5 pooled ceilings (mean across 12 regimes) for Identity, State, Context, Expression, Contrast + peak RSS `<= 3072 MiB` |

Each of the 12 regimes averages 3 independently sampled cohorts (`B=32`, `N=1152`, `G=72`, total **36 hidden cohorts / 41,472 cells**). Every cohort enforces all `CONTRACT.md` return invariants (ordinary finite `np.ndarray`, `P >= 0`, `|row_sum(P) - 1| <= 1e-5`, per-cell `RMS(H) <= 0.25`, `|mean_token(H)| <= 1e-5`, finite pooled vectors, strictly positive decoded `Q`).

---

## 3. Discrimination Control Matrix

All Role B wrong-control harnesses are stored privately in `authoring/bme-244-neurips-sctrilemma-balancing-ident/b-controls/` (never inside `tasks/`). Every wrong control failed cleanly with `reward = 0.0`, including two strong baselines (`c4`, `c5`) and an additional cross-check against Role A's `strong_competent_baseline`:

| Control | Description | Reward | Cases (Pass/Total) | Failed Families | Pooled Metrics (`Id / St / Cx / Ex / Cn`) |
|---|---|---:|---:|---:|---|
| `c1_nop` | Untouched starter `panel/vae.py` (`NotImplementedError`) | **0.0** | 2 / 3 | 1 | n/a (exception on boundary check) |
| `c2_standalone_bypass` | Attempts to mutate frozen `self.output_proj.bias` & return uniform bypass | **0.0** | 2 / 3 | 1 | n/a (caught by model state-digest check) |
| `c3_decoupled_naive` | Direct plug-in capture division + linear ambient subtraction (`H=0`) | **0.0** | 6 / 23 | 5 | `0.2646 / 0.1255 / 0.0972 / 0.1798 / 0.2980` (all 5 pooled + all 12 regimes fail) |
| `c4_strong_competent_baseline` | EB `standard`, EB `empty`, James-Stein shrunk `track`, capture inversion + ambient subtraction + count-weighted ridge onto 6 lineages × 3 programs + zero-mean `H` Adam optimization | **0.0** | 6 / 23 | 5 | `0.1492 / 0.0828 / 0.0457 / 0.1493 / 0.2795` (all 5 pooled + all 12 regimes fail) |
| `c5_strong_percell_zinb_fixed_nuisance` | Full PyTorch batched ZINB forward MAP over 6 lineages × 3 programs with fixed EB controls, raw `track`/`tracer`, flat prior, `H=0` | **0.0** | 22 / 23 | 1 | `0.0861 / 0.0551 / 0.0223* / 0.0897 / 0.1797` (`Context` exceeds `0.0209`) |
| `role_a_strong_competent_baseline` (cross-check) | Alternating block gains + iteratively reweighted robust Fisher scoring + 6-lineage averaging + `H` optimization (without explicit structural-zero EM) | **0.0** | 20 / 23 | 2 | `0.1245* / 0.0621* / 0.0161 / 0.0910 / 0.1362` (fails `R06` on 3 axes + pooled `Identity` & `State`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively via `harbor run -e docker`:

| Run | Harbor Reward | Harbor Exceptions | Verifier Cases | Verifier Elapsed | Peak RSS | Timeout Ratio (`600 s`) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | **0** | **23 / 23** | **24.22 s** (38 s total job) | **952.97 MiB** (`<= 3072 MiB`) | **24.8×** (`>= 4×`) |
| `nop` | **0.0** | **0** | **2 / 3** | **0.03 s** (14 s total job) | **510.92 MiB** | n/a |

### Oracle Continuous SLA Headroom Table

Every continuous SLA (all 5 pooled ceilings and all 12 × 5 = 60 regime ceilings) clears the required `>= 15%` fair oracle headroom:

| Metric | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime Oracle | Regime Ceiling | Worst-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| **Identity** | `0.081606` | `0.1125` | **27.46%** | `0.102355` | `0.148` | **30.84%** | `R06_heavy_zi_dropout` |
| **State** | `0.043127` | `0.059` | **26.90%** | `0.051078` | `0.073` | **30.03%** | `R06_heavy_zi_dropout` |
| **Context** | `0.014322` | `0.0209` | **31.47%** | `0.018597` | `0.0265` | **29.82%** | `R10_sparse_empty_ambient_drift` |
| **Expression** | `0.069396` | `0.0915` | **24.16%** | `0.076006` | `0.106` | **28.30%** | `R10_sparse_empty_ambient_drift` |
| **Contrast** | `0.118806` | `0.185` | **35.78%** | `0.140527` | `0.250` | **43.79%** | `R07_extreme_lineage_skew` |

### Per-Regime Oracle Breakdown (Mean of 3 Independent Cohorts Each)

| Regime | Identity | State | Context | Expression | Contrast | Pass |
|---|---:|---:|---:|---:|---:|:---:|
| `R01_balanced_reference` | 0.0626 | 0.0352 | 0.0099 | 0.0575 | 0.0921 | PASS |
| `R02_heavy_ambient_soup` | 0.0958 | 0.0495 | 0.0159 | 0.0755 | 0.1316 | PASS |
| `R03_sparse_standards_probe_att` | 0.0965 | 0.0480 | 0.0151 | 0.0709 | 0.1150 | PASS |
| `R04_confounded_exposure_cond` | 0.0670 | 0.0367 | 0.0115 | 0.0617 | 0.1066 | PASS |
| `R05_low_depth_variable_lib` | 0.0625 | 0.0378 | 0.0129 | 0.0663 | 0.1182 | PASS |
| `R06_heavy_zi_dropout` | 0.1024 | 0.0511 | 0.0142 | 0.0749 | 0.1109 | PASS |
| `R07_extreme_lineage_skew` | 0.0909 | 0.0457 | 0.0176 | 0.0757 | 0.1405 | PASS |
| `R08_strong_donor_cond_programs` | 0.0749 | 0.0399 | 0.0148 | 0.0674 | 0.1193 | PASS |
| `R09_high_overdispersion_bursty` | 0.0677 | 0.0390 | 0.0121 | 0.0667 | 0.1088 | PASS |
| `R10_sparse_empty_ambient_drift` | 0.0913 | 0.0466 | 0.0186 | 0.0760 | 0.1370 | PASS |
| `R11_sublibrary_condition_capture` | 0.0732 | 0.0394 | 0.0135 | 0.0646 | 0.1182 | PASS |
| `R12_coupled_multistress` | 0.0947 | 0.0487 | 0.0158 | 0.0755 | 0.1274 | PASS |

---

## 5. Hygiene & Cleanup

- Removed temporary manual build image `bmebench-b-bme-244-neurips-sctrilemma-balancing-ident:verify`; confirmed zero running/orphaned containers.
- Confirmed `tasks/bme-244-neurips-sctrilemma-balancing-ident/tests/` contains only `test.sh` and `run_eval.py` with zero provenance leaks and no `tests/Dockerfile`.
