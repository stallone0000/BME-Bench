# Role B Blind Independent Grader Report — `bme-206-neurips-brainpro-process-condition` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Audit
- **Strict Blindness**: Designed, calibrated, and froze the complete hidden verifier (`tests/test.sh`, `tests/grade.py`) strictly from agent-visible public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **SHA-256 & Anonymity Audit**:
  - All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
  - Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
  - `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64` and keeps the default root user required by Harbor.
- **Real-BME-Systems Authenticity**:
  - Genuine neuro-signal inverse reconstruction integrated directly into the upstream `SpatialLearner` / `MaskedWindow` / `channels` EEG processing stack (`fine_grade_spatial_filters`, `coarse_grade_spatial_filters`, `brain_region_aware_reconstruction_loss`, 60-lead 10-10 montage & 24 hemispheric regions).
  - Causal 100 ms frame-by-frame streaming recovery with zero lookahead, continuous 50 Hz + 80 Hz calibrated test excitation, unknown per-lead drifting gains, fractional delays `d in [0, 2]`, wandering baselines, unannounced montage resynchronizations, colored common-reference drift + blink excursions, persistent asymmetric packet erasures, and up to 20% unflagged contact faults (transients, attenuation, electrode bridging + excess white noise).
- **Contract Clarity**: `CONTRACT.md` is mathematically unambiguous, self-consistent, and exact on every acquisition equation, boundary condition (`t = -2, -1`), early-stopping rule, and SLA ceiling.

## 2. Independent Hidden Verifier Design (`tests/test.sh`, `tests/grade.py`)
- **Harbor 0.28.0 Main-Container Architecture**: No `tests/Dockerfile`; `tests/test.sh` enforces 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`), cleans up temp scratch via `trap cleanup EXIT`, runs `/tests/grade.py` under a 580 s `timeout` guard inside the 600 s verifier budget, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **7 Weighted Hard Hidden Families (40 Total Checks)**:
  1. `frozen_integrity` (4 checks): exact byte-identical SHA-256 checks on `channels.py`, `window.py`, and the 3159-byte prefix of `spatial.py` through `    # Extension point\n`, plus clean module import.
  2. `calibration_adjoint` (6 checks): direct forward-hook linear basis verification (`fields.T @ e_c == fine_pre(e_c) + coarse_pre(e_c)`, max abs error `<= 1e-10`) across full 60-lead, shuffled 35-lead, `1e3`/`1e-3` fine-dominant and coarse-dominant rescaled banks, uneven groups with midline `Z` leads, and minimal 1-grouped-lead + all-midline montage, plus strict read-only and plain `np.ndarray` float64 checks.
  3. `interface_replay_causality` (4 checks): 12-frame prefix replay containing explicit received zeros (`visible=True, eeg=0`), non-writeable input arrays (`flags.writeable=False`), interleaved distinct session B on a fresh model instance, replay agreement `<= 1e-9` µV, strict causal prefix invariance under future-frame perturbation (`<= 1e-9` µV), and `<= 1000` µV bounds on modes, `S`, `D`, and `X`.
  4. `protocol_affective` (4 regimes × 28 sessions = 112 sessions): Affective (`cue=0`) across `nominal_mixed`, `overlap_drift_blink`, `faults_resync_beta`, and `sparse_asym_dropout`.
  5. `protocol_motor` (4 regimes × 28 sessions = 112 sessions): Motor (`cue=1`) across the same 4 adversarial regimes.
  6. `protocol_residual` (4 regimes × 28 sessions = 112 sessions): Residual (`cue=2`) across the same 4 adversarial regimes.
  7. `pooled_sla_and_resources` (14 checks): Pooled 336-session RMS and worst-regime RMS on all 6 axes (`combined`, `shared`, `selected`, `increment`, `features`, `seam`), peak RSS `<= 3072 MiB`, and wall-clock `<= 580 s`. Implements exact contract early-stopping per regime when all 6 regime lower bounds exceed ceilings.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

| Run | Reward | Checks Passed | Exceptions | Verify Sec | Peak RSS (MiB) | Timeout Margin (`600 / verify`) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `harbor oracle` | **1.0** | **40 / 40** | 0 | 96.859 s | 540.77 | 6.19× (`>= 4×`) |
| `harbor nop` | **0.0** | 6 / 12 | 0 | 0.033 s | 504.94 | — |

### Oracle Quantitative SLA & Headroom Table (336 Sessions, 12 Regimes)

| Axis | Unit | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst-Regime | Regime Ceiling | Worst-Regime Headroom | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Combined | µV | 2.2412 | 2.680 | **16.37%** | 2.5008 | 3.190 | **21.60%** | PASS |
| Shared | µV | 1.0868 | 1.360 | **20.08%** | 1.2113 | 1.535 | **21.09%** | PASS |
| Selected | µV | 1.0122 | 1.260 | **19.66%** | 1.1832 | 1.460 | **18.96%** | PASS |
| Increment | µV/sample | 0.8178 | 1.035 | **20.98%** | 0.8779 | 1.105 | **20.55%** | PASS |
| Features | dimensionless | 0.1440 | 0.178 | **19.07%** | 0.1512 | 0.198 | **23.63%** | PASS |
| Seam | µV/sample | 1.8971 | 2.320 | **18.23%** | 2.0664 | 2.490 | **17.01%** | PASS |

All 12 continuous SLA axes (6 pooled + 6 worst-regime) lie cleanly inside the **16.37%–23.63%** headroom band (`>= 15%` required on every axis).

## 4. Discrimination Controls Matrix (5 Independent Wrong Controls)

All wrong control scripts are stored privately in `authoring/bme-206-neurips-brainpro-process-condition/b-controls/` (never inside `tasks/`) and evaluated against the frozen `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread BLAS/PyTorch):

| Control | Description | Reward | Checks | Sessions Run | Pooled (`Comb / Shr / Sel / Inc / Feat / Seam`) | Failing Families / Axes |
| --- | --- | ---: | :---: | :---: | --- | --- |
| 1. `nop` (Harbor) | Untouched starter workspace (`NotImplementedError`) | **0.0** | 6 / 12 | 0 / 336 | N/A | `calibration_adjoint` (0/6) |
| 2. `standalone_bypass` | Compilable bypass ignoring coarse regional bank in `adjoint` + static ridge decoder | **0.0** | 6 / 12 | 0 / 336 | N/A | `calibration_adjoint` (0/6) |
| 3. `decoupled_per_frame` | Exact `adjoint`, noise-subspace fault filter, trend-orth pilot `(g, d)`, per-frame demeaned WLS (no AR(2) dynamics or cross-frame state) | **0.0** | 16 / 40 | 199 / 336 (early-stop LB) | `9.60 / 2.29 / 1.50 / 3.20 / 0.673 / 9.97` | All 12 regimes & all 6 axes (pooled + worst-R) |
| 4. `strong_competent_baseline` | Bug-free full implementation: exact `adjoint`, rank-8 noise-subspace fault pre-screen + IRLS, iterative EM pilot `(g, d)` + resync tracking, exact fractional delay `(1-f, f)`, AR(2) dynamics + adaptive blink `r_innov_sd`, joint within-frame `(Z, r, b)` MAP smoother — propagates diagonal marginal variance `diag(P_prev)` instead of dense cross-frame `b–Z–r` covariance | **0.0** | 20 / 40 | 336 / 336 (439.8 s, no timeout) | `3.56 / 2.14 / 2.00 / 0.818 / 0.194 / 1.79` (WorstR: `4.46 / 2.89 / 2.20 / 0.887 / 0.207 / 1.99`) | **Passes** `increment` & `seam`, **FAILS** all 12 regimes & 4/6 competing axes (`combined`, `shared`, `selected`, `features`) |
| 5. `round0_adapted` | Archived Round-0 winning strategy (AR(2) smoother + common reference + held-out packet downweighting, assuming zero delay/no pilot/no drifting baseline state) adapted to streaming frames | **0.0** | 16 / 40 | 200 / 336 (early-stop LB) | `9.42 / 2.29 / 1.49 / 2.10 / 0.658 / 5.28` | All 12 regimes & all 6 axes (pooled + worst-R) |

## 5. Verdict
- **Status**: `ready_for_c`
- All 5 wrong controls (including a genuinely strong, bug-free classical smoother and the archived Round-0 winning strategy) fail cleanly (`0.0`).
- Native Harbor 0.28.0 double baseline confirms `oracle = 1.0` (`40/40`, 96.86 s, 540.77 MiB RSS, 16.37%–23.63% headroom on all 12 continuous axes, 0 exceptions) and `nop = 0.0` (0 exceptions).
- Manual Docker verification image `bmebench-b-bme-206-neurips-brainpro-process-condition:verify` has been removed with zero orphaned containers left running.
