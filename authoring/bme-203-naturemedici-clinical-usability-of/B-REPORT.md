# Role B Independent Blind Verifier Report — `bme-203-naturemedici-clinical-usability-of`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blindness**: Designed and wrote the complete independent verifier (`tests/reference.py`, `tests/populations.py`, `tests/run_verifier.py`, `tests/test.sh`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or prior test drafts. On the very first blind run against Harbor `oracle`, the independent reference audit agreed with the oracle across all 4,718,592 graded entries to `1.55e-15` (final calibrated run: `3.55e-15`).
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 hashes of all 8 public files against `PUBLIC-HANDOFF.md` and grepped `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper titles, author surnames, venues, DOIs, URLs, usernames, hostnames, and internal paths. Zero leaks found (only standard Apache 2.0 template URLs in `environment/LICENSE`).
- **Container & Base Image Check**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/PyTorch env caps, and has zero external/network dependencies.
- **Real-BME-Systems Authenticity**: Authentic extension of the upstream `MultiModal_Mixed_Attention_MIL` PyTorch oncology architecture (`att_mil.py`, `MIL/model/torch_utils.py`), combining exact retrospective multimodal model auditing (endpoint landmark calibration, Cox/Breslow survival score across time bands with tied deaths and censored risk sets, cross-modal decoder MSE, and exact 6-order Shapley optional-modality attribution) with constrained Eulerian-graph multi-objective discrepancy minimization (`P = 256`, 48 standardized columns, exact 8-pattern joint availability balance, and coupled per-population safety SLAs).
- **Contract Clarity**: `CONTRACT.md` is unambiguous and mathematically self-consistent (even 4-bit mask counts guarantee Eulerian orientation feasibility for exact mask balance; all tie/landmark/scale-floor rules are fully specified).

## 2. Independent Hidden Verifier Architecture (`tasks/bme-203-naturemedici-clinical-usability-of/tests/`)
- `tests/test.sh`: Main-container Harbor 0.28.0 verifier entrypoint (`chmod +x`), enforces 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=2`), cleans temp dirs via `trap cleanup EXIT`, runs `/tests/run_verifier.py` under `timeout 560s`, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of 57 mandatory checks pass, else `0.0`).
- `tests/reference.py`: Independent double-precision CPU reference for `audit` (Blocks 0–3), SVD `Null(B^T)` residual scales `E_c` with survival-block `0.4×` per-`z` floor and `1e-16` global floor, exact 8-pattern mask balance validation, and coupled safety scores `(3*S_j + sum_{k!=j} S_k)/6`.
- `tests/populations.py`: Deterministic generator for **12 hidden clinical populations × 16 independent cohorts = 192 graded cohorts** (`P = 256`, `N = 512`) across 6 clinical/physical regimes, plus **6 targeted adversarial edge-case cohorts** (`P = 16`, `N = 32`).
- `tests/run_verifier.py`: Runs 9 verification families (57 test cases total):
  1. `contract_integrity` (4 cases): Byte-exact SHA-256 preservation of `att_mil.py` prefix up to and including `    # PANEL EXTENSION\n` (pre- and post-run), byte-exact SHA-256 of `MIL/model/torch_utils.py`, clean class import.
  2. `anti_bypass_and_hooks` (3 cases): Forward hooks on all 14 submodules (`encoders[0..3]`, `fc_mus[0..3]`, `decoders[0..3]`, `attention`, `head`) + **10 independent component weight-perturbation sensitivity probes** verifying candidate output shifts and tracks the exact perturbed reference (`<= 1e-8 + 1e-8*|ref|`).
  3. `immutability_and_determinism` (3 cases): Bitwise immutability of model `state_dict` and all input tensors, deterministic repeat execution, and pair-order permutation + left/right swap validity.
  4. `edge_case_audit_invariants` (6 cases): Exact landmark boundaries (`T = 6, 12, 24` with tied deaths & simultaneous censoring), empty survival bands, all-censored zero-death cohort, recorded all-zero feature vectors with `mask == True`, `+25.0` log-hazard bias shift stability, and rank-0 identical-mask `B = 0`.
  5. `graded_audit_accuracy_192` (12 cases, 1 per population): Exact tolerance (`<= 1e-8 + 1e-8*|ref|`) and full hook firing across all 192 cohorts (4,718,592 elements).
  6. `graded_exact_mask_balance_192` (12 cases, 1 per population): Exact Arm A == Arm B counts for all 8 joint availability patterns across all 192 cohorts.
  7. `graded_pooled_block_slas` (4 cases): Inclusive checks against pooled ceilings `[0.0145, 0.01595, 0.0152, 0.0144]`.
  8. `graded_population_safety_slas` (12 cases, 48 checks): Inclusive checks against per-population coupled safety ceilings `[0.0178, 0.0190, 0.0178, 0.0170]` in every one of the 12 populations.
  9. `resource_limits` (1 case): Peak RSS `< 3.0 GiB`.

### Hidden Clinical Regimes (12 Populations × 16 Cohorts = 192 Graded Cohorts)
| Regime Family | Populations | Adversarial / Clinical Stress Characteristics |
| --- | --- | --- |
| 1. Case Mix & Multi-Center Shifts | `pop_00_balanced_multicenter`, `pop_01_eight_center_shift` | 4-center baseline & 8-center domain shifts (LDH/NLR, CT/slide center offsets) |
| 2. Follow-Up & Survival Extremes | `pop_02_heavy_censoring_ties`, `pop_03_sparse_late_high_hazard` | Heavy pre-6m/24m censoring, tied death times, exact landmarks `T=6,12,24`, sparse/empty `(24,∞)` band + high hazard spread |
| 3. Testing Access & Mask Topology | `pop_04_fragmented_cross_mask`, `pop_05_scarce_recorded_zeros` | Elevated cross-mask pairing (tight Eulerian cycle constraints) & scarce imaging/pathology with recorded all-zero vectors (`mask=True`) |
| 4. Acquisition & Cross-Modal Shift | `pop_06_heavy_tail_acquisition`, `pop_07_modality_discordance` | Student-t heavy-tailed CT/slide artifacts & rotated/discordant modality latent factors + sharper attention |
| 5. Pathology & Calibration Drift | `pop_08_metastatic_miscalibrated`, `pop_09_responder_bimodal_pdl1` | High-burden metastatic cohort with head bias drift (low DCR ~25%) & high-PD-L1 bimodal responder cohort (high DCR ~75%) |
| 6. Leverage, Rank-Deficiency & Coupling | `pop_10_high_leverage_outliers`, `pop_11_rank_deficient_coupled` | ~8% extreme-leverage clinical/imaging outliers & restricted 5-of-8 mask subset (rank-deficient `B`, nonunique minimizer `v`) |

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `0` Harbor exceptions, `57/57` checks passed.
  - `total_verify_sec = 57.624s` (`audit = 11.931s`, `allocate = 14.518s`), well within `verifier.timeout_sec = 600.0s` (**10.4×** timeout margin, `>= 4×` required).
  - `peak_rss_gib = 0.5489 GiB` (`< 3.0 GiB`).
  - `max_audit_abs_err = 3.55e-15` (vs tolerance `1e-8`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` Harbor exceptions, `7/57` passed (`50` failed), `total_verify_sec = 24.787s`.

### Oracle vs Strong-Competent Baseline vs Contract Ceilings
| Metric / Block | Contract Ceiling | Harbor Oracle | Oracle Headroom | `ctrl4_strong_competent` | Baseline Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled: Endpoint calibration | `0.01450` | `0.01227` | **+15.40%** | `0.02156` | -48.66% (FAIL) |
| Pooled: Survival score | `0.01595` | `0.01216` | **+23.76%** | `0.02747` | -72.22% (FAIL) |
| Pooled: Cross-modal error | `0.01520` | `0.01223` | **+19.56%** | `0.02671` | -75.75% (FAIL) |
| Pooled: Optional test dependence | `0.01440` | `0.01213` | **+15.76%** | `0.02378` | -65.13% (FAIL) |
| Max Safety: Endpoint calibration | `0.01780` | `0.01351` | **+24.11%** | `0.02683` | -50.76% (FAIL) |
| Max Safety: Survival score | `0.01900` | `0.01330` | **+29.98%** | `0.03006` | -58.19% (FAIL) |
| Max Safety: Cross-modal error | `0.01780` | `0.01360` | **+23.58%** | `0.02903` | -63.11% (FAIL) |
| Max Safety: Optional test dependence | `0.01700` | `0.01316` | **+22.58%** | `0.02816` | -65.65% (FAIL) |

Every single pooled SLA lands inside the **15%–24% fair headroom sweet spot** (`15.40%–23.76%`), and every per-population coupled safety SLA has **22.58%–29.98%** headroom.

## 4. Independent Wrong-Control Discrimination Matrix (`b-controls/`)
All 5 private wrong controls were run inside `bmebench-b-bme-203-naturemedici-clinical-usability-of:verify` (`--rm --cpus=2`, 2-thread BLAS/OMP/Torch caps; image cleaned afterward):

| Control | Description | Pass / Total | Reward | Failed Families | Max Audit Err |
| --- | --- | ---: | ---: | --- | ---: |
| `ctrl1_nop` | Untouched starter workspace (`zeros`) | `7 / 57` | `0.0` | 7 families (`anti_bypass_and_hooks`, `immutability_and_determinism`, `edge_case_audit_invariants`, `graded_audit_accuracy_192`, `graded_exact_mask_balance_192`, `graded_pooled_block_slas`, `graded_population_safety_slas`) | `105.80` |
| `ctrl2_standalone_bypass` | Re-implements `audit` directly from `state_dict` via `F.linear`/`F.batch_norm` without executing model modules (bit-exact `0.0` audit error, bypasses hooks) | `21 / 57` | `0.0` | 5 families (`anti_bypass_and_hooks`: 2/3, `edge_case_audit_invariants`: 6/6, `graded_audit_accuracy_192`: 12/12, `graded_pooled_block_slas`: 4/4, `graded_population_safety_slas`: 12/12) | `0.0` |
| `ctrl3_decoupled_naive` | Exact `audit` via real hooks + exact Eulerian mask balance, optimizes only Block 0 without `B`-projection or multi-block coupling | `41 / 57` | `0.0` | 2 families (`graded_pooled_block_slas`: 4/4, `graded_population_safety_slas`: 12/12); pooled `[0.240, 0.651, 0.944, 0.947]` | `0.0` |
| `ctrl4_strong_competent` | Exact `audit` via real hooks + exact SVD `Null(B^T)` scales & survival floor + 8-restart Eulerian greedy local search over all self-loops, all 2-cycles on parallel arcs, and all 2-loop pairs | `41 / 57` | `0.0` | 2 families (`graded_pooled_block_slas`: 4/4, `graded_population_safety_slas`: 12/12); fails ALL 4 pooled axes by 49%–76% and ALL 12 populations' safety limits by 51%–66% | `0.0` |
| `ctrl5_audit_boundary_bug` | Subtle survival boundary bugs (`T==L` death treated as `y=0`, censored-at-`t` excluded from risk set) | `37 / 57` | `0.0` | 5 families (`anti_bypass_and_hooks`: 2/3, `edge_case_audit_invariants`: 1/6, `graded_audit_accuracy_192`: 1/12, `graded_pooled_block_slas`: 4/4, `graded_population_safety_slas`: 12/12) | `1.061` |

## 5. Verdict
`ready_for_c` — All blind verification, Day-1 anonymity, real-BME-systems authenticity, anti-bypass, fair headroom (`>= 15%`), timeout margin (`10.4×`), Docker hygiene, and 5/5 wrong-control discrimination criteria pass.
