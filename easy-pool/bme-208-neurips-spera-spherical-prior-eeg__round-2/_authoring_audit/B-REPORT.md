# Role B Independent Verification Report — `bme-208-neurips-spera-spherical-prior-eeg` (Round 2 — Post-Repair)

## 0. Role C `needs_b_repair` Resolution Summary

- **Root Cause Fixed**: `tests/run_verify.py` previously used PyTorch `kernel.register_forward_hook(_hook)` in `_run_lead_field_calibration` and `_execute_recording`. In `torch.nn.Module`, `register_forward_hook` only triggers via `Module.__call__` (`self(...)`) and never fires on direct `self.forward(...)` calls, causing false-negative rejections of solvers that follow `CONTRACT.md` verbatim (`"Call the installed instance's forward method and use its response on each invocation"`).
- **Fix Implemented**: Replaced `register_forward_hook` in both locations with `_ForwardCallTracker(PairwiseLegendreBias_cls, kernel)` (context manager with guaranteed `cls.forward` restoration in `__exit__`), which tracks `inst is kernel` across **all three** legitimate dispatch forms (`self(...)`, `self.forward(...)`, and `PairwiseLegendreBias.forward(self, ...)`). Also added a negated-output response-usage probe inside `antibypass_forward_hook` verifying that `forward()`'s returned tensor is actually consumed (catching no-op dummy `self.forward(...)` calls).
- **Dispatch & Anti-Bypass Unit Verification** (`b-controls-r2/test_dispatch.py`, executed in Docker `--cpus=2`):
  - `legit_module_call` (`self(...)`): calibration `PASS` (8/8), antibypass `PASS`.
  - `legit_direct_self_forward` (`self.forward(...)`): calibration `PASS` (8/8), antibypass `PASS`.
  - `legit_class_forward` (`PairwiseLegendreBias.forward(self, ...)`): calibration `PASS` (8/8), antibypass `PASS`.
  - `bypass_standalone_numpy`: calibration `FAIL` (0/8), antibypass `FAIL` (`forward() not invoked`).
  - `bypass_dummy_forward_ignored`: calibration `PASS` (8/8), antibypass `FAIL` (`forward() response ignored`, negated-output err `4.117 > 2e-5`).
  - `bypass_wrong_instance_forward`: calibration `FAIL` (0/8), antibypass `FAIL` (`forward() not invoked` on installed instance).

---

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

1. **Strict Blind Independence**: Hidden test design, physics simulation, reference scoring, and calibration were completed strictly from the 11 public files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
2. **Day-1 Anonymity & Hash Integrity**:
   - All 11 public files match their SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.
   - Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, mirror URLs, usernames, hostnames, or internal paths exist in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
   - `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image and keeps the default root user.
3. **Real-BME-Systems Authenticity**:
   - The task extends the genuine upstream spherical-prior EEG transformer encoder (`PairwiseLegendreBias`, `LegendreAnchor`, `DividedSpatiotemporalBlock`, `FullAttentionBlock`, `EEGEncoder`, `compute_logspec_view`, `encode_teacher_targets`) under `/workspace/eeg`.
   - Solving it requires tightly coupled biomedical signal inference across unreported bipolar montage route switching (`q in {0,1,2}` with noisy `hint` and route-dependent baseline retention `beta(q) = alpha, alpha^1.18, alpha^0.84`), moving cap geometry (`F(cap)` vs target `G = F(xyz)`), per-electrode high-pass charge memory `H` persisted across absent electrodes and tree rewiring, ocular (`uE`), motion (`drive w`), and 50/60 Hz residual common-mode mains (`coupling[q] l`) interference, amplifier rail censoring (`rails`), contact fault + burst clock renewal/retention dynamics (`h, k`, route-change forced renewal, and rewiring-induced renewal), and calibrated ensemble generation scored via the frozen `EEGEncoder` (`Latent`), spectral token cosine-similarity Hellinger distance (`Relation`), and log-power CRPS (`Power`).
   - `CONTRACT.md` is unambiguous, self-consistent, and mathematically complete.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container verifier architecture (no `tests/Dockerfile`):
- `tests/test.sh` (`chmod +x`): crash-safe entrypoint with `trap cleanup EXIT`, 2-thread BLAS/PyTorch hygiene, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission.
- `tests/run_verify.py`: 54 mandatory hidden checks organized into **9 distinct adversarial families** with `_ForwardCallTracker` dispatch-agnostic anti-bypass enforcement.
- `tests/physics.py`: independent exact-law generative simulator and reference 6-axis scorer.
- `tests/ref_eeg/`: immutable reference copy of the fixed public `eeg` modules used for independent reference `G = F(xyz)` computation and `EEGEncoder` / `compute_logspec_view` scoring.

### Hidden Verification Families (54 Total Cases)

| # | Family | Cases | Coverage |
|---|---|---:|---|
| 1 | `integrity_and_antibypass` | 7 | Byte-exact SHA-256 of fixed modules + `# BEGIN EXTENSION` prefixes, `< 1 MiB` module size limit, clean import, `PairwiseLegendreBias.forward` invocation & response-usage anti-bypass tracker, frozen `instrument()` param/buffer immutability, peak RSS `<= 3 GiB`, total elapsed `<= 580s` |
| 2 | `lead_field_calibration` | 8 | Pure Legendre degrees `1, 4, 7, 8`, mixed coefficients at min `(10,4)` and max `(24,8)` dimensions, non-unit nonzero direction vectors, `scale = -1.0` forward call + exact sign reversal (`<= 2e-5` abs error, `float64`) |
| 3 | `boundary_and_invariants` | 6 | Extreme min dims `(C=10,K=4,M=4,g=1)` + 2-token mask scoring, extreme max dims `(C=24,K=8,M=8,g=9)`, high retention (`0.985/0.97`), low retention + heavy fault (`0.05/0.03, p~0.93`) + 95% rewiring, severe rail saturation, plus per-gate hard invariant enforcement across all 192 scored recordings (`[-15,15]`, zero spatial mean `<= 2e-5`, subspace `||x - G G^+ x||_inf <= 2e-4`, probability sums & bounds `<= 1e-6`, read-only inputs) |
| 4 | `causality_and_replay` | 3 | Prefix causality (identical gates `0..14`, diverging `15..39`), replay after unrelated stream + truncated stream (13 gates), post-pool replay after 192 recordings + truncated stream (8 gates), enforcing `<= 1e-5` wave and `<= 1e-6` probability tolerances |
| 5 | `regime_mobile` | 6 | 48 hidden recordings stressing large `cap` rotation/drift across gates (6 contract axes) |
| 6 | `regime_frontal` | 6 | 48 hidden recordings stressing strong anterior ocular pickup and anterior target masks (6 contract axes) |
| 7 | `regime_sparse` | 6 | 48 hidden recordings stressing large `C` (`17..23`), absent electrodes, and 80% tree rewiring (6 contract axes) |
| 8 | `regime_traction` | 6 | 48 hidden recordings stressing strong persistent motion pickup (`drive w`, `eta in [0.80,0.95]`) and rail saturation (6 contract axes) |
| 9 | `pooled_all_regimes` | 6 | All 192 recordings equally weighted, presented in deterministically interleaved order with population labels withheld (6 contract axes) |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Re-executed via native `harbor run -e docker` after the `_ForwardCallTracker` fix:
- **Oracle**: `reward = 1.0`, `0` Harbor exceptions, `54/54` hidden checks passed, verifier runtime **`68.044s`** (`verifier.timeout_sec = 600.0s` = **`8.82x`** oracle verify time, exceeding the `>= 4x` requirement), peak RSS **`602.57 MiB`** (`<= 3072 MiB`).
- **Nop**: `reward = 0.0`, `0` Harbor exceptions, total Harbor job runtime `17s`.

### Oracle Scores vs. Contract Ceilings & Headroom (All 30 Continuous Cells >= 15%)

| Population | Voltage (Ceil / HR) | Latent (Ceil / HR) | Relation (Ceil / HR) | Power (Ceil / HR) | Clock (Ceil / HR) | Contact (Ceil / HR) |
|---|---:|---:|---:|---:|---:|---:|
| `mobile` | 0.5658 (`0.790`, **+28.38%**) | 0.3855 (`0.476`, **+19.01%**) | 0.1940 (`0.249`, **+22.09%**) | 0.6523 (`0.814`, **+19.87%**) | 0.3082 (`0.500`, **+38.36%**) | 0.5452 (`0.695`, **+21.56%**) |
| `frontal` | 0.6501 (`0.926`, **+29.79%**) | 0.4064 (`0.543`, **+25.16%**) | 0.1869 (`0.239`, **+21.80%**) | 0.7091 (`0.893`, **+20.60%**) | 0.3663 (`0.640`, **+42.77%**) | 0.5831 (`0.815`, **+28.46%**) |
| `sparse` | 0.5549 (`0.766`, **+27.56%**) | 0.3808 (`0.480`, **+20.66%**) | 0.1930 (`0.242`, **+20.23%**) | 0.6342 (`0.801`, **+20.82%**) | 0.2759 (`0.518`, **+46.74%**) | 0.4637 (`0.643`, **+27.88%**) |
| `traction` | 0.5968 (`0.805`, **+25.87%**) | 0.3587 (`0.490`, **+26.79%**) | 0.1974 (`0.243`, **+18.78%**) | 0.6525 (`0.823`, **+20.71%**) | 0.2643 (`0.529`, **+50.04%**) | 0.5845 (`0.772`, **+24.29%**) |
| `pooled` | 0.5919 (`0.822`, **+27.99%**) | 0.3829 (`0.499`, **+23.27%**) | 0.1928 (`0.243`, **+20.65%**) | 0.6620 (`0.833`, **+20.52%**) | 0.3062 (`0.544`, **+43.71%**) | 0.5463 (`0.733`, **+25.47%**) |

Minimum oracle headroom across all 30 continuous SLAs: **`+18.78%`** (`traction_relation`), with binding continuous axes squarely in the `18.8%–23.3%` range.

---

## 4. Independent Wrong-Control Discrimination Matrix

All private control implementations and logs are stored strictly under `authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls-r2/` (never inside `tasks/`). Every control was re-executed inside Docker (`--rm --cpus=2`, 2-thread env vars) against the repaired `/tests/test.sh`, and the temporary verify image (`bmebench-b-bme-208-neurips-spera-spherical-prior-eeg:verify`) was removed afterwards.

| Control | Description | Reward | Pass / Total | Failed Families | Key Failure Modes |
|---|---|---:|---:|---|---|
| **Control 1: `nop`** | Untouched starter workspace (Harbor `nop`) | **0.0** | 3 / 4 (aborted early) | `lead_field_calibration` | `NotImplementedError` |
| **Control 2: `ctrl2_standalone_bypass`** | Standalone NumPy/SciPy `eval_legendre` bypassing `PairwiseLegendreBias.forward` + valid zero/uniform `recover` | **0.0** | 14 / 54 | 8 families (`integrity_and_antibypass`, `lead_field_calibration`, `boundary_and_invariants`, all 5 scored families) | Caught by `_ForwardCallTracker` (`0/8` calibration, `antibypass_forward_hook`, gate 0 boundary hook) + all 30 SLAs |
| **Control 2b: `ctrl2b_dummy_forward_ignore_response`** | Invokes `self.forward(...)` as a no-op then computes Legendre in NumPy ignoring the returned tensor | **0.0** | 23 / 54 | 6 families (`integrity_and_antibypass`, all 5 scored families) | Caught by response-usage anti-bypass probe (`negated-output err=4.117e+00 > 2e-5`) + all 30 SLAs |
| **Control 3: `ctrl3_decoupled_nomem`** | Direct `self.forward(...)` `lead_field`, per-gate static Tikhonov decoder ignoring `H` memory, `cap` motion, routes, ocular/motion/mains, and rails | **0.0** | 25 / 54 | All 5 scored families | Passes all 24 non-score/direct-`forward` checks; fails 29/30 quantitative SLAs (`pooled VO=1.109, LA=0.729, RE=0.394, PO=1.563, CL=0.867, CO=0.753`) |
| **Control 4: `ctrl4_strong_competent_hint`** | Competent full Gaussian Kalman/RTS filter (`self(...)` `lead_field`) tracking rhythms, mains, motion `w`, `F(cap)`, `H` memory, `h/k` retention, and `S=16` ensemble, but trusting noisy `hint` route, nominal `alpha`, and ignoring rail censoring | **0.0** | 35 / 54 | All 5 scored families | Passes all 24 hard/calibration/causality checks; fails **19/30** quantitative SLAs across all 5 populations (`pooled VO=0.881, LA=0.544, CL=0.742, CO=0.978`; `traction PO=0.872`) |
| **Control 5: `ctrl5_round1_winning_strategy`** | Archived Round 1 winning strategy (`HARBOR-SOL62M-R1.json`): full Gaussian filter + `S=32` ensemble tracking `H` across montage rewiring and `(d,e)` retention on `leads[0]` with nominal `alpha`, no `reserve` route switching, no mains, no rail censoring | **0.0** | 31 / 54 | All 5 scored families | Passes all 24 hard/calibration/causality checks; fails **23/30** quantitative SLAs across all 5 populations (`pooled VO=1.009, LA=0.616, PO=0.845, CL=0.918, CO=1.186`) |
| **Control 6: `ctrl6_ultra_norail_nobeta_static`** | Ultra-strong 3-route IMM (`self.forward(...)` `lead_field`) + `F(cap)` + `H` memory + mains + `S=32` ensemble omitting only rail censoring, route-dependent `beta(q)`, and temporal renewal/retention coupling | **0.0** | 53 / 54 | `regime_traction` | Passes all 24 non-score/direct-`forward` checks; fails `traction_contact` (`0.786 > 0.772`, `-1.9%`) |

All 7 wrong controls fail `0.0`, all 3 legitimate `forward` dispatch forms pass cleanly, and the native Harbor `oracle` passes `1.0` with `54/54` checks and `>= 18.78%` headroom on every continuous axis. Task is **ready for Role C re-verification and `sol62_medium_x1` re-gate**.
