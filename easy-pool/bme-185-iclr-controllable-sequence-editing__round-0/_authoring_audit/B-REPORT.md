# Role B Blind Independent Verification Report — `bme-185-iclr-controllable-sequence-editing`

## 1. Pre-Check & Authenticity Audit
- **Blind Independence**: All hidden verifier code (`tasks/bme-185-iclr-controllable-sequence-editing/tests/{test.sh,verify_submission.py,hidden_cohorts.py}`) was designed, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/{CONTRACT.md,Dockerfile,model.py,panel.npz,smoke.py}`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/` or prior authoring logs.
- **Public File & Anonymity Audit**:
  - All 7 public files match `PUBLIC-HANDOFF.md` SHA-256 hashes verbatim.
  - `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets single-threaded numerical environment variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
  - Zero provenance leaks (no paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, or shared paths) in `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
  - `environment/panel.npz` contains only normalized `(1980,1,1,0,0,0)` numerical state-dict arrays.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream biomedical longitudinal lab sequence-editing neural model (`LabModel` with `TransformerEncoder`, `DateTimeEmbedding`, `concept_proj`, `concept_act=GELU`, `inference_edit`). The task requires implementing causal autoregressive simulation through `LabModel.inference_edit` and retrospective Bayesian nonlinear/discrete inverse reconstruction of correlated metabolic log edits (`Glucose`, `WBC`, `Lactate`) jointly with overlapping discrete Rademacher calibration error sources (`{-1, +1}^K`) observed via concentration-space pooled aliquots across all 8 lab channels.
- **Contract Clarity**: `CONTRACT.md` has no contradictions, undocumented tie-breaks, or hidden traps.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **`tests/test.sh`**: Crash-safe Harbor 0.28.0 main-container verifier entrypoint (`trap cleanup EXIT`, `mkdir -p /logs/verifier`, single-threaded BLAS/Torch env vars, guaranteed valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/abnormal exit).
- **`tests/verify_submission.py`** + **`tests/hidden_cohorts.py`**: Freshly generates all hidden cohorts (`12` equally sized cohorts × `N=64` patients = `768` patients) plus boundary and determinism probes, verifies `22` mandatory checks across `10` structured families (`6` adversarial clinical/assay regimes + `4` integrity/boundary/pooled/resource families):
  1. `contract_and_integrity` (`2` checks): exact byte-for-byte SHA-256 verification of `model.py` outside `# BEGIN EXTENSION` / `# END EXTENSION`, exact SHA-256 of `panel.npz`, single `load_model()` call, frozen float64 CPU eval-mode parameter snapshot, and `concept_act` forward hook integrity.
  2. `boundary_and_invariance` (`2` checks): minimal `T=2` boundary probe (`N=4, T=2, M=10, K=4`) validating types, float64 dtypes, shapes, finiteness, bounds (`[-0.55, 0.55]`, `[-1-1e-10, 1+1e-10]`, `[0.20, 4.00]`), input non-mutation, hook rows `>= N*T`, and independent replay `<= 1e-7`; plus fresh-process repeatability check verifying deterministic outputs (`<= 1e-10`) across two clean subprocess runs.
  3. `pooled_aliquot_deconvolution` (`2` cohorts, `T=14,16`, `M=82,92`, `K=50,56`): heavy 2–4 visit overlapping concentration-space aliquot pooling (`direct_frac=0.20–0.22`) across large metabolic swings (`std_u=0.135–0.172`).
  4. `overlapping_calibration_web` (`2` cohorts, `T=12,14`, `M=88,96`, `K=68,76`): high-`K` multi-source structured overlapping calibration webs across editable (`0–2`) and non-editable (`3–7`) lab channels.
  5. `long_horizon_propagation` (`2` cohorts, `T=16,18`, `M=92,96`, `K=56,60`): maximum horizon `T=18`, up to `44%` missing history draws, irregular `1h–48h` calendar gaps with month/year rollovers, and strong signed clinical `condition` trajectories.
  6. `correlated_multichannel_stress` (`2` cohorts, `T=14,15`, `M=82,86`, `K=52,56`): asymmetric positive/negative cross-channel prior covariance (`+0.72`, `-0.45`, `-0.35`) and channel-withholding counterfactual `keep` masks.
  7. `heteroscedastic_mixed_precision` (`2` cohorts, `T=12,14`, `M=78,88`, `K=48,54`): wide heteroscedastic assay noise (`sigma` spanning `0.0056–0.0185`, >3× ratio) and wide baseline dispersion (`hist_std=0.22`).
  8. `confounded_block_calibration` (`2` cohorts, `T=12,14`, `M=78,86`, `K=50,56`): block-overlapping calibration sources collinear with temporal edit blocks plus cross-channel anchors on labs `3–7`.
  9. `pooled_study_sla` (`5` checks): root-mean-square pooling across all 12 cohorts checked against all 5 `CONTRACT.md` inclusive pooled limits.
  10. `resource_budget` (`1` check): peak RSS memory `<= 3072 MiB` (`3 GiB`).

## 3. Discrimination Control Matrix (`b-controls/`)
All 7 wrong controls were executed privately inside `bmebench-b-bme-185-iclr-controllable-sequence-editing:verify` with `--cpus=2` and single-threaded numerical libraries; all 7 scored `reward = 0.0`:

| Control | Description | Reward | Pass/Total | `diff_u` (<=0.0352) | `log_p_edit` (<=0.0240) | `log_p_other` (<=0.00216) | `contrast` (<=0.0114) | `calib` (<=0.00755) | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nop` | Untouched starter workspace | `0.0` | 3/9 | — | — | — | — | — | `NotImplementedError` on `T=2` probe |
| `standalone_bypass` | Deep-copied private model bypassing `self.concept_act` hook | `0.0` | 3/9 | — | — | — | — | — | Caught by anti-bypass hook (`0 < N*T` rows) |
| `decoupled_naive` | Diagonal `factor` prior + log-linearized pooling + no ch 3–7 Jacobian | `0.0` | 5/22 | FAIL | FAIL | FAIL | FAIL | FAIL | Range `[0.20,4.00]` violation on 10 cohorts; 5/5 SLA failure (2×–7×) on remaining 2 |
| `strong_continuous_gn` | Full nonlinear batched Gauss-Newton + exact `LabModel` Jacobian + exact `factor` + exact `mix` + continuous Gaussian/box relaxation for `s` | `0.0` | 5/22 | 0.03891 (1.11×) | 0.02740 (1.14×) | 0.00234 (1.08×) | 0.01273 (1.12×) | 0.01344 (1.78×) | Fails all 12/12 cohorts (0/6 families) & all 5/5 pooled SLAs |
| `strong_alternating_map` | Full nonlinear batched Gauss-Newton alternating exact `u\|s` & discrete coord-descent `s\|u` without Schur-complement marginalization | `0.0` | 5/22 | 0.07134 (2.03×) | 0.05222 (2.18×) | 0.00491 (2.27×) | 0.02373 (2.08×) | 0.02614 (3.46×) | Fails all 12/12 cohorts (0/6 families) & all 5/5 pooled SLAs |
| `strong_1pass_linear_icm` | Single-pass `u=0` linearization + Schur complement + deterministic 1-flip ICM hard MAP `{-1,+1}` | `0.0` | 5/22 | 0.04105 (1.17×) | 0.03268 (1.36×) | 0.00289 (1.34×) | 0.01505 (1.32×) | 0.01397 (1.85×) | Fails all 12/12 cohorts (0/6 families) & all 5/5 pooled SLAs |
| `independent_bayes_gibbs` | 3-iter nonlinear Gauss-Newton + Schur complement + 6-restart 1-flip ICM + 80-sweep Rao-Blackwellized Gibbs (no coupled pair/block moves) | `0.0` | 18/22 | 0.03190 (PASS) | 0.02217 (PASS) | 0.00182 (PASS) | 0.01025 (PASS) | 0.00866 (1.15×) | Fails `overlapping_calibration_web` (0/2), `long_horizon_propagation` (1/2), and `pooled_calib` |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `22/22` checks passed, verifier runtime `12.157 s` (`verifier.timeout_sec = 600.0 s` -> **49.4×** timeout margin), peak RSS `683.84 MiB` (`<= 3072 MiB` -> **4.5×** memory margin).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `3/9` checks passed, verifier runtime `0.021 s`.

### Oracle Headroom Table (Pooled & Worst-Case Per-Cohort)
| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst Cohort Oracle | Cohort Limit | Min Cohort Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `diff_u` | 0.026305 | 0.03520 | **+25.3%** | 0.030019 | 0.03980 | **+24.6%** |
| `log_p_edit` | 0.018187 | 0.02400 | **+24.2%** | 0.020500 | 0.02720 | **+24.6%** |
| `log_p_other` | 0.001522 | 0.00216 | **+29.5%** | 0.001858 | 0.00255 | **+27.1%** |
| `contrast` | 0.008380 | 0.01140 | **+26.5%** | 0.009984 | 0.01295 | **+22.9%** |
| `calib` | 0.003785 | 0.00755 | **+49.9%** | 0.004833 | 0.00965 | **+49.9%** |

### Per-Cohort Oracle Breakdown
| Cohort | Regime Family | `diff_u` | `log_p_edit` | `log_p_other` | `contrast` | `calib` | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `pooled_aliquot_1` | `pooled_aliquot_deconvolution` | 0.029895 | 0.020455 | 0.001699 | 0.009717 | 0.002846 | PASS |
| `pooled_aliquot_2` | `pooled_aliquot_deconvolution` | 0.030019 | 0.020500 | 0.001858 | 0.009984 | 0.003909 | PASS |
| `calib_web_1` | `overlapping_calibration_web` | 0.023903 | 0.016576 | 0.001396 | 0.007908 | 0.004363 | PASS |
| `calib_web_2` | `overlapping_calibration_web` | 0.025647 | 0.017999 | 0.001456 | 0.008534 | 0.004058 | PASS |
| `long_horizon_1` | `long_horizon_propagation` | 0.027969 | 0.019343 | 0.001573 | 0.008715 | 0.004336 | PASS |
| `long_horizon_2` | `long_horizon_propagation` | 0.028713 | 0.019735 | 0.001629 | 0.009303 | 0.004790 | PASS |
| `corr_multich_1` | `correlated_multichannel_stress` | 0.025627 | 0.017989 | 0.001434 | 0.007356 | 0.003736 | PASS |
| `corr_multich_2` | `correlated_multichannel_stress` | 0.026116 | 0.018447 | 0.001521 | 0.007533 | 0.003957 | PASS |
| `hetero_mixed_1` | `heteroscedastic_mixed_precision` | 0.021579 | 0.014652 | 0.001226 | 0.006812 | 0.001906 | PASS |
| `hetero_mixed_2` | `heteroscedastic_mixed_precision` | 0.022519 | 0.015413 | 0.001341 | 0.007175 | 0.002131 | PASS |
| `confounded_blk_1` | `confounded_block_calibration` | 0.025997 | 0.018042 | 0.001533 | 0.008527 | 0.003184 | PASS |
| `confounded_blk_2` | `confounded_block_calibration` | 0.026185 | 0.018066 | 0.001497 | 0.008330 | 0.004833 | PASS |

## 5. Verdict
`ready_for_c` — Independent blind verifier verified with Harbor 0.28.0 (`oracle = 1.0`, `nop = 0.0`, `0` exceptions), `7/7` wrong controls rejected (`0.0`), zero provenance leaks, and clean Docker/environment hygiene.
