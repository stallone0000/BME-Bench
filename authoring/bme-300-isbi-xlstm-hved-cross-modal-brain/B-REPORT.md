# Role B Blind Independent Grader & Verification Report — `bme-300-isbi-xlstm-hved-cross-modal-brain`

## 1. Pre-Check & Real-BME-Systems Authenticity Audit
- **Day-1 Anonymity & Provenance Audit**: Audited `instruction.md`, `task.toml`, and all files under `environment/` (`Dockerfile`, `CONTRACT.md`, `engine.py`, `memory.py`, `fusion.py`, `branches.py`, `smoke.py`), plus our new verifier under `tests/`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found.
- **Container & Base Image**: `environment/Dockerfile` uses the authorized `bmebench-base-imaging-gpu:arm64` image, retains default `root` user, and enforces `OMP_WAIT_POLICY=PASSIVE` and 2-thread BLAS/OpenMP/PyTorch limits.
- **Real-BME-Systems Authenticity**: Verified authentic integration of upstream HVED Product-of-Experts (`fusion.GaussianBank.forward`), bidirectional parallel mLSTM spatial retrieval (`memory.retrieve` called along all 3 axes by `engine.spatial`), and paired cross-branch scSE/csSE gating (`branches.PairedGate.forward`) on a coupled multi-contrast postoperative brain MRI inverse problem (quadratic receive bias field, wrapped phase-encode ghosting, spatially varying Rician magnitude noise, isotropic partial-volume PSF blur, and 15-regime missing-modality synthesis/segmentation).

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Designed and implemented strictly from `CONTRACT.md` without inspecting `solution/`:
- `test.sh`: Harbor 0.28.0 main-container entry point (`chmod +x`), creates `/logs/verifier`, cleans temporary directories via `trap cleanup EXIT`, enforces 2 CPU threads and the 560 s suite timeout, and guarantees structured `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
- `synth_exams.py`: Deterministic independent 3D synthetic postoperative brain MRI generator (`596` `28x28x28` exams across all `15` nonempty contrast subsets: `192` T1c-only, `160` T1-only, `32` FLAIR-only, `80` T2-only, and `12` each for the `11` multi-contrast subsets, plus `12x12x12` interface crops). Models correlated GM/WM parenchymal anatomy, irregular non-concentric tumor compartments (WT `14–22 mm`, TC `9–14 mm`, patchy ET rim, rim-interrupting fluid cavity, priority `4 > 3 > 1 > 2 > 0`), site-specific contrast panels with smooth biological deviations (`|dev| <= 0.032`), exact isotropic Gaussian PSF with half-sample symmetric reflection (`psf in [0.55, 0.88]`), smooth quadratic log-gain receive fields with mixed terms saturating at `±0.45`, single-sided / symmetric two-sided / half-period wrapped `y`-ghosting (`total |weight| < 0.22`), and spatially varying Rician magnitude noise (`noise in [0.014, 0.042]`, modulation `[0.55, 1.75]`).
- `worker.py`: Isolated fresh-process inference runner that loads `synth_exams.py` privately by path (stripping verifier directory from `sys.path`), verifies non-mutation of inputs, instruments and verifies genuine execution through `GaussianBank.calibrate`, `GaussianBank.forward`, `memory.retrieve` (3x per exam), `PairedGate.decode`, and `PairedGate.forward` (detecting monkey-patching/bypass), checks stdout transport hygiene, measures peak RSS (`<= 3 GiB`), and evaluates exact `float64` losses.
- `grade.py`: Orchestrates **8 hidden verification families** (`48` checks total):
  1. `integrity_and_antibypass` (7 checks): SHA-256 byte-identity of frozen `engine.py` & `memory.py`, exact prefix byte-identity through `# Extension` and external AST immutability in `fusion.py` & `branches.py`, AST verification that both method bodies changed from starter ignoring docstrings, and runtime operator-call / anti-monkeypatch / input-immutability verification.
  2. `interface_determinism_and_resources` (6 checks): `12x12x12` interface checks across 3 masks, forward-vs-reverse-order bitwise determinism, fresh-process bitwise determinism, `<= 3 GiB` peak RSS budget, `<= 540s` / `<= 560s` runtime budget, and stdout transport cleanliness.
  3. `single_contrast_t1c_stress` (2 checks: 192 exams invariants + 5 regime ceilings).
  4. `single_contrast_t1_stress` (2 checks: 160 exams invariants + 5 regime ceilings).
  5. `single_contrast_flair_stress` (2 checks: 32 exams invariants + 5 regime ceilings).
  6. `single_contrast_t2_stress` (2 checks: 80 exams invariants + 5 regime ceilings).
  7. `multi_contrast_subsets_stress` (22 checks: 11 multi-contrast regimes x 12 exams = 132 exams, invariants + 5 ceilings each).
  8. `pooled_quantitative_slas` (5 checks: unweighted 15-regime pooled means against exact `CONTRACT.md` ceilings).

## 3. Independent Wrong-Control Discrimination Matrix
All 4 independent controls were evaluated in isolated Docker containers (`--rm --cpus=2 --memory=4g --network=none`, 2-thread BLAS/OMP/Torch) against the frozen Role B verifier:

| Control | Description | Reward | Checks Passed | Integrity / Anti-Bypass | Pooled WT (`<=0.01935`) | Pooled TC (`<=0.08835`) | Pooled ET (`<=0.1144`) | Pooled Comp (`<=0.0281`) | Pooled Grad (`<=0.0184`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `11/48` | `5/7` (bodies unchanged) | `0.46827` | `0.75191` | `0.78576` | `0.11181` | `0.06754` |
| `ctrl2_bypass` | Runtime monkey-patch of `PairedGate.forward` | `0.0` | `12/48` | `6/7` (bypass caught) | `0.43625` | `0.73708` | `0.71069` | `0.10571` | `0.05597` |
| `ctrl3_decoupled` | Scalar median gain + convex local/context blend | `0.0` | `13/48` | `7/7` | `0.29032` | `0.60005` | `0.55762` | `0.10299` | `0.05755` |
| `ctrl4_strong_baseline` | 2-step IRLS quadratic bias + exact 1/2-sided FFT de-ghosting + Rician debiasing + local `sd` + 3D Potts MRF + PSF-blurred synthesis (no joint forward-PSF likelihood deconvolution / exact gate handling) | `0.0` | `26/48` | `7/7` | `0.10936` | `0.41238` | `0.40397` | `0.07964` | `0.02920` |

`ctrl4_strong_baseline` passes `13/22` multi-contrast checks and all integrity/interface/resource checks, yet fails `6` of `8` families (all 4 single-contrast regimes, `multi_contrast_subsets_stress`, and all `5/5` pooled quantitative SLAs by `1.6x–5.7x`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed with `harbor run -e docker -p .../tasks/bme-300-isbi-xlstm-hved-cross-modal-brain -a {oracle,nop}`:
- **Harbor `oracle`**: `reward = 1.0`, `48/48` checks passed, `0` Harbor exceptions, `0/596` hard exam failures, `oracle_verify_sec = 122.45 s` (`main = 105.98 s`, `4.90x` below `verifier.timeout_sec = 600.0 s`; `82.9 s` uncontended), peak RSS `565.53 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `11/48` checks passed, `0` Harbor exceptions, `57.23 s`, peak RSS `557.55 MiB`.

### Oracle vs Strong Baseline vs Ceilings & Headroom Table
| Metric | Strong Baseline (`ctrl4`) | Harbor Oracle | `CONTRACT.md` Ceiling | Oracle Headroom |
|---|---:|---:|---:|---:|
| Pooled WT Dice loss | `0.109360` | `0.014829` | `0.01935` | **+23.4%** |
| Pooled TC Dice loss | `0.412377` | `0.063155` | `0.08835` | **+28.5%** |
| Pooled ET Dice loss | `0.403974` | `0.084615` | `0.1144` | **+26.0%** |
| Pooled Completion RMSE | `0.079641` | `0.021421` | `0.0281` | **+23.8%** |
| Pooled Gradient RMSE | `0.029196` | `0.014222` | `0.0184` | **+22.7%** |
| Max-Regime WT Dice loss (`t1c`) | `0.459385` | `0.064682` | `0.0827` | **+21.8%** |
| Max-Regime TC Dice loss (`t2`) | `0.672033` | `0.203304` | `0.27` | **+24.7%** |
| Max-Regime ET Dice loss (`t1`) | `0.991263` | `0.304352` | `0.411` | **+25.9%** |
| Max-Regime Completion RMSE (`t1`) | `0.159179` | `0.043032` | `0.057` | **+24.5%** |
| Max-Regime Gradient RMSE (`t1`) | `0.044417` | `0.023194` | `0.0301` | **+22.9%** |

All 10 continuous SLAs exhibit `21.8%–28.5%` fair oracle headroom (`>= 15%`), while every wrong control cleanly scores `0.0`. Temporary verification Docker image `bmebench-b-bme-300-isbi-xlstm-hved-cross-modal-brain:verify` has been removed. Verdict: **`ready_for_c`**.
