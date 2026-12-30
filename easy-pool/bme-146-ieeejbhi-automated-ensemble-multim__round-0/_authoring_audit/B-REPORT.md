# Role B Blind Independent Verification Report — `bme-146-ieeejbhi-automated-ensemble-multim`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, and froze the entire hidden verifier (`tests/test.sh`, `tests/grade.py`, `tests/worker.py`) and all 6 independent wrong controls exclusively from public agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/`.
- **Day-1 Anonymity & Provenance Scan**: Verified all 11 public files match the SHA-256 digests in `PUBLIC-HANDOFF.md` with zero paper/author/venue/DOI/arXiv/GitHub/dataset-source or local path/user leaks. Audited `tests/` identically (`TESTS_ANONYMITY_CLEAN`).
- **Base Image & Runtime**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64` as default `root` with single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`).
- **Real-BME-Systems Authenticity**: Task preserves the authentic upstream multimodal six-class skin lesion ensemble architecture (`BaseClassifier`, `Classifier`, `ImageTabularClassifier`, `late_fusion_predict_prob`, `IntegratedGradientsWrapperJoint`, `IntegratedGradientsWrapperVision`, `search_weights`) with frozen binary64 inference pipeline (`src/models.py`, `src/panel.py`, `src/review.py`) and three mathematically coupled requirements:
  1. Regularized simplex log-loss calibration (`search_weights`, KKT gap $\le 10^{-7}$),
  2. Exact analytical piecewise-linear Integrated Gradients along the simultaneous straight ray $t \in [0, 1]$ (`explain`, entry & completeness error $\le 2\times 10^{-7}$),
  3. Joint 4-matrix sparse review reduction from $N=256$ to $k=19$ variants (`reduce_panel`, pooled RMS $\le 0.000328\text{–}0.000335$ and every-regime RMS $\le 0.000395$ across 12 regimes $\times$ 12 lesions = 144 lesions).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **`tests/test.sh`**: Sets `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, cleans temp directory via `trap cleanup EXIT`, executes `python3 -I /tests/grade.py`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crashes.
- **`tests/worker.py`**: Persistent isolated subprocess (`python3 -I`, `/workspace` on `sys.path`, `/tests` stripped from `sys.path`, binary pipe IPC decoupled from candidate `stdout` so stray prints cannot break IPC). Restores each `Panel` via frozen `src.review.restore`, optionally attaches forward hooks on `panel.fixed` and `panel.joint` and hashes all inputs & `panel.state_dict()` before/after `review(...)`, and reports peak RSS.
- **`tests/grade.py`**: Independently computes NumPy binary64 forward logits/probabilities, exact KKT calibration gap, exact analytical piecewise-linear Integrated Gradients (with `np.errstate` exact breakpoint tracing across both `Camera` and `Classifier` ReLU layers and exact zero derivative on identically zero segments), simplex/sparsity bounds, and all four standardized fidelity matrices.

### Hidden Test Families (69 Mandatory Checks across 18 Families)
1. **`frozen_integrity_and_antibypass` (6 checks)**: Exact SHA-256 byte verification of `src/models.py`, `src/panel.py`, `src/review.py`; worker import path check; `panel.fixed` & `panel.joint` PyTorch forward-hook execution proof; zero-mutation immutability check on `panel` state and all 6 input arrays.
2. **`edge_invariants` (5 adversarial probes, all respecting `CONTRACT.md` shapes $N=256, k=19, H\in\{16,18,20\}$)**:
   - `P01_boundary_simplex_calibration`: Dominant member + miscalibrated $10^{-5}$ members forcing boundary simplex KKT faces ($w_h = 0$).
   - `P02_zero_segment_and_negative_od_kinks`: Identically zero `Camera` & `Classifier` neurons (zero-derivative segment check), exact all-zero image row, strictly negative/positive optical densities, dense ReLU switching.
   - `P03_tied_risk_and_constant_columns`: Duplicate variants producing exact malignancy-risk ties (testing lower-index tie-break in $b_j$) and all-unknown symptom chart columns (testing $\sigma_d = \max(10^{-5}, \dots)$).
   - `P04_immutability_and_antibypass_hooks`: Interior near-tied simplex calibration on $H=20$ with hook & immutability assertions.
   - `P05_determinism_repeat`: Repeated execution probe verified bit-for-bit (`<= 1e-12`).
3. **`calibration_144_lesions` (1 check over 144 lesions)**: Simplex, finiteness, KKT gap $\le 10^{-7}$, `prob` max error $\le 10^{-9}$.
4. **`evidence_144_lesions` (1 check over 144 lesions / 36,864 pairs)**: Exact IG max entry error $\le 2\times 10^{-7}$ and completeness $| \sum_g \text{attr}_{i,g} - (F(u_i) - F(0)) | \le 2\times 10^{-7}$.
5. **`sparsity_and_simplex_144_lesions` (1 check over 144 lesions)**: `float64`, finite, $v \ge 0$, $|\sum v - 1| \le 10^{-10}$, $\text{nnz}(v > 0) \le 19$.
6. **Twelve Named Clinical Acquisition & Chart Regimes (`regime_R01` .. `regime_R12`, 12 lesions each = 48 regime checks, limit $\le 0.000395$ each)**:
   - `R01_daylight_complete` ($H=16$), `R02_flash_glare_missing` ($H=18$), `R03_lowlight_high_iso` ($H=20$), `R04_vignette_oblique` ($H=16$), `R05_motion_defocus` ($H=18$), `R06_hair_ruler_occlusion` ($H=20$), `R07_melanin_od_shift` ($H=16$), `R08_bimodal_protocol` ($H=18$), `R09_boundary_risk_cluster` ($H=20$), `R10_sparse_chart_missing` ($H=16$), `R11_ensemble_conflict` ($H=18$), `R12_joint_harsh_stress` ($H=20$).
7. **`pooled_fidelity_144_lesions` (4 checks)**: Pooled 144-lesion RMS across Diagnosis ($\le 0.000328$), Risk ($\le 0.000330$), Spatial evidence ($\le 0.000330$), Chart evidence ($\le 0.000335$).
8. **`runtime_memory_determinism` (3 checks)**: Determinism repeat on `P05` ($\le 10^{-12}$), wall time $\le 580\text{s}$, combined grader+worker peak RSS $\le 3072\text{ MiB}$.

---

## 3. Wrong-Control Discrimination Matrix (All 6 Controls Fail `0.0`)

All private controls live strictly under `authoring/bme-146-ieeejbhi-automated-ensemble-multim/b-controls/` and were tested inside Docker (`--rm --cpus=2 --memory=4g`).

| Control | Description | Reward | Checks Passed | Pooled Diagnosis (`<=0.000328`) | Pooled Risk (`<=0.000330`) | Pooled Spatial (`<=0.000330`) | Pooled Chart (`<=0.000335`) | Primary Failure Modes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 10 / 69 | 0.199010 | 0.208942 | 0.204417 | 0.198948 | Calibration KKT, exact IG, all 52 fidelity checks |
| `ctrl2_standalone_bypass` | Tampered `src/review.py` bypassing `Panel` | **0.0** | 7 / 67 | 0.219197 | 0.226394 | 0.221683 | 0.220658 | Frozen SHA-256, hooks, calibration, IG, fidelity |
| `ctrl3_decoupled_num_ig` | Exact calib + 64-pt Gauss-Legendre IG + Diag/Risk-only Carathéodory LP | **0.0** | 24 / 69 | 5.12e-15 | 0.083468 | 0.305256 | 0.338738 | Numerical IG fails kink accuracy; Risk/Spatial/Chart fail |
| `ctrl4_strong_baseline_1swap` | **Strong competent baseline A**: Exact calib + exact analytical IG + Joint FCFW + single-start exact-QR 1-swap | **0.0** | 17 / 69 | 0.001512 | 0.001388 | 0.001571 | 0.001447 | Passes all calib/IG/integrity; fails all 52 fidelity checks (4.2x–4.8x over limit) |
| `ctrl5_strong_baseline_carath` | **Strong competent baseline B**: Exact calib + exact analytical IG + HiGHS Carathéodory-25 BFS + greedy backward drop | **0.0** | 17 / 69 | 0.005082 | 0.005212 | 0.006130 | 0.005815 | Passes all calib/IG/integrity; fails all 52 fidelity checks (15x–18x over limit) |
| `ctrl6_multistart10_1swap` | **Very strong heuristic baseline C**: Exact calib + exact analytical IG + 10-restart exact-QR 1-swap | **0.0** | 39 / 69 | 0.000450 | 0.000352 | 0.000461 | 0.000425 | Passes all calib/IG/integrity; fails all 4 pooled matrices and 26/48 regime checks |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` with zero exceptions:
- **Harbor `oracle`**: `reward = 1.0`, **`69 / 69` passed**, `0` exceptions, verifier runtime **`47.681s`** (total Harbor runtime `63s` vs `verifier.timeout_sec = 600.0s` $\Rightarrow$ **`12.6×`** timeout margin, well above `>= 4×`).
- **Harbor `nop`**: `reward = 0.0`, **`10 / 69` passed**, `0` exceptions, verifier runtime **`19.585s`** (total Harbor runtime `35s`).

### Oracle Continuous SLA & Headroom Table

| Metric | Oracle Value | Contract Limit | Headroom |
| --- | ---: | ---: | ---: |
| Max calibration KKT gap (144 lesions) | `4.22e-08` | `1.00e-07` | 57.80% |
| Max probability entry error (144 lesions) | `1.72e-15` | `1.00e-09` | >99.99% |
| Max IG entry error (36,864 pairs) | `2.69e-14` | `2.00e-07` | >99.99% |
| Max IG completeness error (36,864 pairs) | `1.15e-14` | `2.00e-07` | >99.99% |
| Determinism repeat max diff (`P05`) | `0.0` | `1.00e-12` | 100.00% |
| Pooled Diagnosis RMS | `0.000216` | `0.000328` | **34.12%** |
| Pooled Risk RMS | `0.000217` | `0.000330` | **34.15%** |
| Pooled Spatial Evidence RMS | `0.000221` | `0.000330` | **33.15%** |
| Pooled Chart Evidence RMS | `0.000220` | `0.000335` | **34.39%** |
| Worst-Regime Diagnosis RMS (`R12`) | `0.000249` | `0.000395` | **37.02%** |
| Worst-Regime Risk RMS (`R12`) | `0.000250` | `0.000395` | **36.82%** |
| Worst-Regime Spatial Evidence RMS (`R12`) | `0.000254` | `0.000395` | **35.66%** |
| Worst-Regime Chart Evidence RMS (`R12`) | `0.000251` | `0.000395` | **36.43%** |
| Verifier Wall Time | `47.681s` | `580.0s` (`600.0s` Harbor) | **91.78%** |
| Combined Peak RSS (Grader + Worker) | `1114.28 MiB` | `3072.0 MiB` | **63.73%** |

### Oracle Per-Regime Fidelity Breakdown (Limit `<= 0.000395` for All Entries)

| Regime | Diagnosis | Risk | Spatial Evidence | Chart Evidence |
| --- | ---: | ---: | ---: | ---: |
| `R01_daylight_complete` | 0.000211 | 0.000218 | 0.000221 | 0.000220 |
| `R02_flash_glare_missing` | 0.000225 | 0.000225 | 0.000225 | 0.000227 |
| `R03_lowlight_high_iso` | 0.000222 | 0.000218 | 0.000221 | 0.000221 |
| `R04_vignette_oblique` | 0.000210 | 0.000218 | 0.000218 | 0.000220 |
| `R05_motion_defocus` | 0.000241 | 0.000237 | 0.000246 | 0.000240 |
| `R06_hair_ruler_occlusion` | 0.000244 | 0.000239 | 0.000240 | 0.000244 |
| `R07_melanin_od_shift` | 0.000168 | 0.000175 | 0.000182 | 0.000178 |
| `R08_bimodal_protocol` | 0.000186 | 0.000186 | 0.000194 | 0.000189 |
| `R09_boundary_risk_cluster` | 0.000246 | 0.000237 | 0.000245 | 0.000242 |
| `R10_sparse_chart_missing` | 0.000167 | 0.000177 | 0.000175 | 0.000174 |
| `R11_ensemble_conflict` | 0.000204 | 0.000212 | 0.000211 | 0.000214 |
| `R12_joint_harsh_stress` | 0.000249 | 0.000250 | 0.000254 | 0.000251 |

## 5. Docker Hygiene & Final Disposition
- Removed temporary verification image `bmebench-b-bme-146-ieeejbhi-automated-ensemble-multim:verify` and confirmed zero stray files in `tasks/bme-146-ieeejbhi-automated-ensemble-multim/tests/`.
- Status: **`ready_for_c`**.
