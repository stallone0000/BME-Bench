# Role B Independent Verification Report — `bme-222-miccai-synthrct-scalable-condition`

## 1. Blind Pre-Check & Authenticity Audit

All pre-checks were completed strictly from public agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`, `A-REPORT.md`, `a-controls/`, or pre-existing test code (`tests/NOTICE` was preserved as required by MIT license compliance).

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper title, author, venue, DOI, arXiv, GitHub URL, hostname, username, internal path, or mirror leaks across `instruction.md`, `task.toml`, and `environment/*`.
- **Docker & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and copies only public source files + `CONTRACT.md`.
- **Real-BME-Systems Authenticity**: Verified genuine paired-slab 3-D diffeomorphic stationary velocity field (SVF) respiratory CT synthesis grounded in the upstream `SpatialTransform`, 7-step scaling-and-squaring `integrate_svf`, `_sliding_slab_starts`, `_build_svf_canvas`, and `_refine_grouped_svf` architecture.
- **Contract Consistency**: Verified `CONTRACT.md` has zero ambiguity, exact pullback/renderer definitions, exact centred/one-sided Jacobian determinant formula, exact inclusive pooled and per-regime ceilings across 12 regimes × 2 independent phantoms, and clear editable boundaries.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files installed in `tasks/bme-222-miccai-synthrct-scalable-condition/tests/`:
- `test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint; creates `/logs/verifier`, cleans temporary dirs via `trap cleanup EXIT`, handles candidate crashes/timeouts gracefully, and ensures `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.
- `verify_bme222.py`: Master verifier orchestrating 50 mandatory checks across **15 test families** (static/runtime integrity + boundary stability + 12 adversarial clinical/physical regimes + pooled SLAs).
- `worker_bme222.py`: Persistent isolated Python subprocess importing `/workspace/pipeline.py` once, passing strictly read-only (`write=False`) NumPy float32 arrays under `torch.no_grad()`, verifying zero stdout leakage (both Python-level and OS pipe-level), verifying unmodified protected methods at class & instance level, and executing the runtime anti-bypass causal probe.
- `hidden_suite.py`: Deterministic (`master_seed=20260719`) 12-regime (24 independent 3-D thoracic respiratory phantoms) generator with independent reference `RefSpatialTransform` / `ref_integrate_svf` / `ref_render`, exact float64 `compute_jacobian`, and exact `CONTRACT.md` metrics.
- `NOTICE`: Preserved MIT license notice.

### Hidden Test Families (15 Families, 50 Mandatory Checks)

1. **`integrity_and_antibypass` (7 checks)**:
   - Exact SHA-256 byte checks on `/workspace/pipeline.py`, `/workspace/transform.py`, and the protected suffix of `/workspace/fusion.py` from `    def _build_svf_canvas` through EOF.
   - Worker startup + class/instance runtime integrity of `_build_svf_canvas`, `_refine_grouped_svf`, `pipeline.decode`, `pipeline.render`, `SpatialTransform`, `integrate_svf`.
   - **Causal Anti-Bypass Probe**: Executes `Decoder.calibrate` + `_refine_grouped_svf` assembly (`S-1` calls), then runs a fresh `Decoder()` with a smooth sinusoidal `col(code)` velocity perturbation orthogonal to degree-$\le 2$ polynomials added to `merged`. Requires non-trivial `calibrate` output (`std > 0.05`, `max > 0.1`) and genuine sensitivity to `merged` (`rms(out2 - out1) / rms(expected_delta) >= 0.08`). Catches any standalone bypass that ignores `merged` (`ratio = 0.0`).
   - Determinism & zero cross-case state leakage (`R01_p0` re-run after all 24 cases must agree within `1e-4`).
   - Strict zero-byte stdout cleanliness (Python + OS stdout) for binary transport safety.
2. **`boundary_and_stability` (2 checks)**:
   - Zero-field edge case (`raw=0, nav=0`, `S=2, L=8, D=11`) verifying finite float32 output, `|v| <= 40`, `0 < J < 4`, and `rms <= 0.1 mm`.
   - Peak RSS memory check (`<= 3072 MiB`).
3. **12 Adversarial Biomedical Regimes (2 independent phantoms each = 36 checks: 24 per-phantom safeguard/dup-query checks + 12 per-regime SLA checks)**:
   - `R01_baseline_nominal`: Standard 3-slab thoracic anatomy (`S=3, L=12`), nominal quadratic drift, face scatter, blobs, and nav outliers.
   - `R02_deep_excursion_nonlinear`: Deep diaphragmatic excursion (`amp_scale=1.70`) with strong nonlinear `||exp(v) - v||` divergence.
   - `R03_pleural_sliding_shear`: Sharp pleural boundary (`sharp_pleura=True`, `shear_scale=2.2`) with tangential pleural sliding shear.
   - `R04_long_stack_drift_chain`: Long 5–6 slab stack (`S=6, L=10, D=33` and `S=5, L=10, D=29`) with heavy degree-2 drift (`drift_scale=3.0`), defeating pairwise chaining.
   - `R05_heavy_crop_face_noise`: Strong heteroscedastic axial crop-face scatter (`scatter_face=0.48`), targeting seam Transition RMS.
   - `R06_coherent_slab_artifacts`: Prominent localized spatially coherent Gaussian artifact blobs (`blob_amp=1.8`).
   - `R07_sparse_outlier_navigators`: Sparse uneven per-state navigators (`26–60` pts/state), 18% gross vector outliers (`8 mm`), plus valid-zero navigator measurements.
   - `R08_anisotropic_spacing`: Strongly anisotropic voxel spacings (`[3.5, 1.4, 1.4]` and `[1.4, 3.0, 2.6]` mm).
   - `R09_extrapolation_hysteresis`: Ill-conditioned `code` (`cond=3.5`), amplitude extrapolation (`1.25×`), negated query, and exact duplicate query row consistency check.
   - `R10_padding_and_aspect`: Extreme high-end padding (`S=2, L=16, D=17`, 7 padded slices) vs exact zero-padding (`S=5, L=10, D=30`) with non-square `H != W` (`20×32` and `30×20`).
   - `R11_high_contrast_pathology`: High-contrast vessels, ribs, spine, and focal pulmonary nodules (`ct_contrast=1.25`).
   - `R12_combined_adversarial`: Simultaneous 4–5 slab stack, anisotropic spacing, strong excursion/shear, heavy drift/face scatter, coherent blobs, 14% nav outliers, and extrapolation.
4. **`pooled_sla` (4 checks)** + OS stdout check (1 check):
   - Inclusive pooled ceilings across all 12 regimes: Landmark `<= 0.0695 mm`, CT `<= 5.8 HU`, Log volume `<= 0.00855`, Transition `<= 0.019 mm`.

---

## 3. Discrimination Control Matrix (11 Independent Wrong Controls)

All wrong-control scripts are stored privately in `authoring/bme-222-miccai-synthrct-scalable-condition/b-controls/` (never inside `tasks/`). Every control was executed end-to-end through `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread BLAS/PyTorch).

| Control | Mechanism Tested / Missing | Pass / Total | Failed Families | Pooled Landmark (`<=0.0695`) | Pooled CT (`<=5.8`) | Pooled LogVol (`<=0.00855`) | Pooled Transition (`<=0.019`) | Anti-Bypass | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `ctrl_nop` | Untouched starter `fusion.py` | 7 / 50 | 15 | inf | inf | inf | inf | FAIL | **0.0** |
| `ctrl_bypass` | Ignores `merged`, caches `scan` in `predict` | 43 / 50 | 7 | 0.0567 | 4.38 | **0.01070** | 0.01271 | **FAIL (ratio=0.0)** | **0.0** |
| `ctrl_naive_linear` | OLS + `residual=0` + `nav≈v` + no smoothing | 34 / 50 | 13 | **0.3008** | **47.77** | **0.03738** | **0.10615** | PASS (1.05) | **0.0** |
| `ctrl_strong_pairwise` | Strong full solver using sequential pairwise overlap chaining | 34 / 50 | 13 | **0.2575** | **37.85** | **0.05664** | **0.11966** | PASS (1.16) | **0.0** |
| `ctrl_strong_vel_nav` | Strong full solver treating `nav` endpoints as velocity | 35 / 50 | 12 | **0.1506** | **11.52** | **0.01367** | **0.02785** | PASS (0.99) | **0.0** |
| `ctrl_strong_bch1` | Strong full solver using 1st-order BCH approx instead of exact 7-step `integrate_svf` | 47 / 50 | 3 (`R06`, `R09`, `pooled_sla`) | 0.0564 | 5.11 | **0.00884** | 0.01589 | PASS (0.99) | **0.0** |
| `ctrl_strong_isotropic` | Strong full solver with isotropic Gaussian smoothing (blurs pleura) | 34 / 50 | 13 | **0.1614** | **6.03** | **0.01907** | **0.03389** | PASS (1.27) | **0.0** |
| `ctrl_strong_no_smooth` | Strong full solver omitting compartment-aware spatial denoising | 44 / 50 | 5 (`R03`, `R08`, `R09`, `R10`, `pooled_sla`) | 0.0341 | 4.54 | **0.00986** | **0.02057** | PASS (1.00) | **0.0** |
| `ctrl_strong_nofeather` | Strong full solver with `residual=0` (50/50 overlap average) | 46 / 50 | 3 (`R05`, `R12`, `pooled_sla`) | 0.0408 | 4.35 | **0.00869** | **0.02110** | PASS (1.25) | **0.0** |
| `ctrl_strong_ols_nofeather` | Exact nonlinear nav + compartment smooth, non-robust OLS + `residual=0` | 34 / 50 | 13 | **0.3734** | **55.15** | **0.04782** | **0.13334** | PASS (1.04) | **0.0** |
| `ctrl_strong_deg1_drift` | Strong full solver removing only degree-1 affine drift | 34 / 50 | 13 | **0.3029** | **48.72** | **0.04996** | **0.11724** | PASS (1.01) | **0.0** |
| `ref_full` *(blind Role B solver)* | Full joint multi-slab + exact `integrate_svf` + feathered `residual` + twicing compartment smooth | **50 / 50** | **0** | **0.0342** (+50.8%) | **4.02** (+30.6%) | **0.00695** (+18.8%) | **0.01168** (+38.5%) | PASS (1.25) | **1.0** |

All 11 wrong/strong-competent controls fail `0.0` across 3–15 distinct families, proving that every core mechanism in `CONTRACT.md` is individually load-bearing.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Harbor Reward | Exceptions | Checks Passed | Verifier Runtime | Peak RSS | Timeout Ratio (`600s / verify`) |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **`1.0`** | `0` | `50 / 50` | **`16.51 s`** (32 s total job) | `759.2 MiB` (`< 3072 MiB`) | **`36.3×`** (`>= 4×`) |
| **`nop`** | **`0.0`** | `0` | `7 / 50` | `13.96 s` (34 s total job) | `0.0 MiB` | — |

### Oracle Quantitative Metrics & Fair Headroom

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Worst Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Landmark (mm)** | `0.041039` | `0.0695` | **+40.95%** | `0.066841` (`R12`) | `0.0845` | **+20.90%** |
| **CT (HU)** | `4.587408` | `5.8000` | **+20.91%** | `6.666292` (`R12`) | `7.1200` | **+6.37%** (`R09`: +14.90%) |
| **Log volume** | `0.005628` | `0.00855` | **+34.17%** | `0.008373` (`R12`) | `0.0108` | **+22.47%** |
| **Transition (mm)** | `0.014150` | `0.0190` | **+25.53%** | `0.019621` (`R09`) | `0.02747` | **+28.57%** |

Additional oracle integrity telemetry:
- `antibypass_probe`: PASS (`refine_calls=2`, `cal_std=1.9284`, `response_ratio=1.1939 >= 0.08`, `stdout_len=0`)
- `zero_field_stability`: PASS (`rms_mm=0.0`, `j_min=1.0`, `j_max=1.0`)
- `determinism_no_state_leak`: PASS (`max_abs_diff=0.0`)
- `stdout_clean_and_runtime_intact` & `worker_os_stdout_empty`: PASS (`0` leaked bytes)
- `memory_budget_3gib`: PASS (`759.2 MiB <= 3072.0 MiB`)

## 5. Verdict

**`ready_for_c`**: The task is authentic, anonymous, cleanly specified, passes native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` with zero exceptions, fast verification (`16.51 s`, `36.3×` timeout margin), strong pooled oracle headroom (`20.9%–41.0%`), and 11/11 wrong & strong-competent controls cleanly fail `0.0`.
