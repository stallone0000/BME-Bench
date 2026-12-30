# Role B Blind Independent Verification Report (Round 2) — `bme-142-naturebiomed-towards-a-general-pur`

## 1. Blind Pre-Check, Role C Repair Closure & Day-1 Anonymity Audit
- **Strict blind independence**: `tasks/bme-142-naturebiomed-towards-a-general-pur/tests/test.sh`, `tests/verify.py`, and `tests/sim.py` were designed and implemented strictly from the agent-visible Round 2 specification (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/` or Role A private artifacts.
- **Role C Round 2 Repair Closure**:
  1. **Deleted contaminated `environment/__pycache__/`**: Removed root-owned `environment/__pycache__/{volume,windows}.cpython-312.pyc` created during inspection, confirmed zero `__pycache__` / `*.pyc` files anywhere in `tasks/bme-142-naturebiomed-towards-a-general-pur/`, verified all 9 public files match `PUBLIC-HANDOFF.md` SHA-256 checksums verbatim, and confirmed zero provenance/path/slug leaks across the entire task directory (`instruction.md`, `task.toml`, `environment/**`, `tests/**`).
  2. **Re-ran native Harbor 0.28.0 `oracle` and `nop` on the cleaned task directory**: Confirmed fresh `oracle = 1.0` (`70/70`, `143.476 s`, `0` exceptions) and `nop = 0.0` (`5/7`, `0.001 s`, `0` exceptions) receipts on the leak-free build context.
  3. **Removed stray Docker image**: Removed `bmebench-b-bme-142-naturebiomed-towards-a-general-pur:verify` (`docker rmi -f`) and confirmed zero stray `bme-142` verification images or containers remain.
  4. **Updated Round 2 `B-REPORT.md` and `B-STATUS.json`**: Replaced stale Round 1 deliverables with full Round 2 documentation and receipts below.
- **Real-BME-Systems Authenticity**: Verified authentic zero-lookahead causal 4D multi-echo EPI fMRI reconstruction executing through the upstream 4D patchify/unpatch and shifted-window `WindowBlock` (`windows.py`, `volume.py`, `run.py`), coupling:
  - Redundancy-selected 4D patch transmission (`WindowBlock.survival`) and non-periodic shifted-window token packing;
  - Unknown 3D head translation (`delta_true`) with biased/drifting/glitched navigator telemetry (`delta`, `nav_drift`, `nav_sd`);
  - Coupled dynamic off-resonance susceptibility distortion (`b0_basis`, `b0_motion`, `b0_amp`, `b0_tau`, alternating `pe_scale`) with diffeomorphic spin-density Jacobian intensity modulation (`J > 0`);
  - Moving-tissue spoiled RF excitation and persistent longitudinal magnetization history (`t1`, `flip`, `rf`, unknown transmit calibration `b[U]`, `0 < m <= 1`, unbroken across flip changes and missing frames);
  - Backward-causal slice acquisition timing (`timing`) and calibrated multi-echo BOLD (`B`) vs echo-independent (`N`) subspace priors (`maps`, `split`, `design`, `amp`, `tau`);
  - Pre-log intensity-conserving half-FOV paired simultaneous-slice (SMS) leakage (`mix`, unknown per-echo offsets `h[E]`, `Y_e + Y_e_p == D_e + D_e_p`);
  - Scanner-fixed receiver coil drift (`coil`, `drift`), isolated voxel spikes, and full-echo-frame readout transients under strict zero-lookahead (`L = 0`) streaming.
- **Container & resource configuration**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, retains default `root` user, pins deterministic single-thread CPU execution (`OMP/OPENBLAS/MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), runs 100% offline (`allow_internet = false`), and `task.toml` allocates `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 1200.0`.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint; creates `/logs/verifier`, cleans temporary working directories via `trap cleanup EXIT`, enforces single-thread deterministic CPU settings, handles candidate crashes/timeouts cleanly, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory hidden checks pass, else `0.0`).
- `tests/sim.py` & `tests/verify.py`: Deterministically generate fresh hidden workloads on every verifier run (`SEED_BASE_SCORED = 2026070000`, `SEED_BASE_PROBES = 2026090000`, **576 scored clips** = 6 acquisition regimes × 96 clips equally split across 2 spatial/temporal cohorts of 48 clips each, plus runtime/order, zero-lookahead causality, and boundary/invariant batches), invoke `/workspace/run.py` cleanly as a subprocess without exposing truth on disk, and evaluate **70 mandatory checks across 13 verifier families**:
  1. `integrity_and_antibypass` (6 checks): exact SHA-256 verification of `windows.py` and `run.py`, exact fixed prefix (`1647` bytes) & signature of `volume.py` up through `    def forward_decoder(self, y, packet):`, rejection of unmodified starter `volume.py`, AST single-definition / anti-rebinding check on `Volume`/`WindowBlock`, and runtime call-path & immutability probe (`WindowBlock.restore == 3`, `Volume.unpatch == 4`, `Volume.forward_decoder == 1`, `torch.is_grad_enabled() == False`, CPU `torch.float64` finite output, bit-exact immutability of `y` and `packet`, intact bindings).
  2. `determinism_and_order` (2 checks): repeat-run determinism and clip-order-permutation independence across all 6 regimes (`max_abs_diff <= 1e-12`).
  3. `zero_lookahead_causality` (11 checks): strict zero-lookahead (`max_abs_diff <= 1e-10` on frames `0..t_cut`) under future `y` + mask perturbations (`t_cut = 0, 6, 12, 26`, including explicit 2-frame gap at `t = 11, 12`), joint perturbation of all 7 future time-indexed telemetry/protocol keys (`delta`, `nav_drift`, `design`, `drift`, `flip`, `rf`, `mix` at `t_cut = 0, 11, 19`), window-shift repacking (`repack_shift`), and prefix truncation to `T_trunc = 8, 13, 21` (including non-multiples of 4) with altered shifts.
  4. `boundary_and_invariants` (7 checks): minimum `(4,4,4,8)` with `K=2, M=1, J=P=Q=R=U=1`; maximum `(12,12,12,48)` with `K=16, M=8, J=P=Q=6, R=4, U=3`; unequal shifted dimensions `(4,12,6,17)` (`M=1`) and `(10,4,12,23)` (`M=K-1`); fully absent stream (`all_missing=True`); single-patch observed stream (`extreme_sparse=True`); and frame-0 triple corruption (echo spike + frame-1 gap + navigator glitch) — all verifying exact shape, finite `float64`, and spatial map-span residual `<= 1e-7`.
  5. `scored_suite` (1 check): completeness, exact shape, finite `float64`, and spatial map-span residual `<= 1e-7` across all 576 scored clips.
  6. `regime_excitation` (6 checks, 96 clips): strong RF excitation profile changes and unknown transmit gain calibration `b[U]`.
  7. `regime_leakage` (6 checks, 96 clips): strong pre-log half-FOV paired simultaneous-slice leakage with unknown offsets `h[E]`.
  8. `regime_motion` (6 checks, 96 clips): abrupt head motion, coupled dynamic `B0`/Jacobian shifts, and biased/drifting/glitched navigator telemetry.
  9. `regime_receiver` (6 checks, 96 clips): heavy receiver coil drift, isolated voxel spikes, and full-echo-frame readout transients.
  10. `regime_loss` (6 checks, 96 clips): aggressive redundancy-driven packet loss, consecutive full-frame gaps, and spatial holes.
  11. `regime_combined` (6 checks, 96 clips): coupled multi-mechanism adversarial stress combining all acquisition effects simultaneously.
  12. `pooled_sla` (6 checks): unrounded arithmetic mean across all 6 regimes against contract ceilings (`BOLD <= 0.198`, `Amplitude <= 0.238`, `Temporal <= 0.238`, `Connectivity <= 0.052`, `Echo <= 0.206`, `Peak-frame <= 0.357`).
  13. `resource_budget` (1 check): combined verifier/child peak RSS `<= 3072.0 MiB` via Linux `getrusage`.

## 3. Independent Wrong-Control Discrimination Matrix (Round 2)
All **6** independent Round 2 wrong controls (stored privately in `authoring/bme-142-naturebiomed-towards-a-general-pur/b-controls/r2/`) were executed inside Docker (`--cpus=2 --memory=4g`, single-thread BLAS/OMP) against the frozen hidden verifier and **all 6 scored `0.0`**:

| Control | Description | Reward | Pass / Total | Pooled (BOLD / Amp / Temp / Conn / Echo / Peak) | Failed Families / Reason |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `5 / 7` | — | `integrity_and_antibypass` (`volume_py_modified_from_starter`) |
| `ctrl2_standalone_bypass` | Compilable bypass replacing `Volume.forward` to skip `WindowBlock.restore` and `Volume.unpatch` | `0.0` | `4 / 7` | — | `integrity_and_antibypass` (`volume_py_fixed_prefix_and_signature`, `volume_ast_single_definitions`) |
| `ctrl3_decoupled_static` | Strictly causal, span-preserving per-frame static multi-echo ridge regression (no motion/B0 warp, spin history, SMS leakage, drift, or temporal GP) | `0.0` | `28 / 70` | `4.069 / 5.037 / 2.810 / 0.547 / 7.201 / 8.046` | All `6/6` regime families (`36/36` checks) and `pooled_sla` (`6/6`) |
| `ctrl4_strong_competent_baseline` | **Strong competent baseline A**: strictly zero-lookahead causal solver with exact GP+design prior, causal navigator EWMA+jump tracker, coupled `b0_motion` + Jacobian `J`, nominal Bloch spin history (`b=0`), nominal SMS linearization (`h=0`), joint coil drift `G`, slice timing `S_e`, and per-voxel Huber IRLS | `0.0` | `28 / 70` | `2.010 / 2.626 / 0.905 / 0.437 / 3.013 / 3.392` | All `6/6` regime families (`36/36` checks) and `pooled_sla` (`6/6`) |
| `ctrl5_r1_winning_2frame_lag` | **Archived Round 1 winning strategy**: 2-frame fixed-lag smoother (`L = 2`, peeking `t+1, t+2`) without Round 2 moving-tissue spin history or pre-log paired SMS leakage | `0.0` | `18 / 70` | `4.937 / 6.053 / 1.172 / 0.585 / 7.259 / 7.320` | `zero_lookahead_causality` (`10/11` failed), all `6/6` regime families (`36/36`), and `pooled_sla` (`6/6`) |
| `ctrl6_strong_2step_image_reg` | **Strong competent baseline B (2-step nonlinear Gauss-Newton)**: strictly zero-lookahead causal solver adding nonlinear `(delta, eta)` image registration against `anat` + `B0` + Jacobian + exact GP+design + coil drift `G` + slice timing + Cauchy IRLS, without unknown transmit gain `b[U]`, unknown SMS offset `h[E]`, or full-echo transient gating | `0.0` | `28 / 70` | `0.846 / 1.081 / 0.404 / 0.285 / 1.276 / 1.514` | All `6/6` regime families (`36/36` checks) and `pooled_sla` (`6/6`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) on Cleaned Task Directory
- **Harbor `oracle`** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-oracle/bme-142-naturebiomed-towards-a-g__oRA8Kjb`):
  - `reward.txt = 1.0`, `0` exceptions, **70 / 70** checks passed across all 13 families.
  - Verifier runtime: **`143.476 s`** (`scored_runner_sec = 71.848 s`) vs `verifier.timeout_sec = 1200.0 s` (**8.36×** timeout margin).
  - Peak RSS: **`696.29 MiB`** (`self = 552.7 MiB`, `child = 696.3 MiB`, `<< 3072.0 MiB` limit).
  - Max determinism & clip-order discrepancy: **`0.000e+00`** (`<= 1e-12`).
  - Max zero-lookahead causality discrepancy across all 11 checks: **`0.000e+00`** (`<= 1e-10`).
  - Max spatial map-span residual across all 576 scored clips: **`8.615e-14`** (`<= 1e-7`).
- **Harbor `nop`** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-nop/bme-142-naturebiomed-towards-a-g__tUTtEPs`):
  - `reward.txt = 0.0`, `0` exceptions, `5 / 7` checks (`4/5` integrity, rejected immediately on unmodified `volume.py` in `0.001 s`, peak RSS `493.36 MiB`).

### Oracle vs Strongest Control (`ctrl6`) vs Contract Ceilings

| Scope / Metric | Harbor Oracle | Strongest Control (`ctrl6`) | Contract Ceiling | Oracle Headroom |
|---|---:|---:|---:|---:|
| **Pooled BOLD** | `0.15140` | `0.84560` (FAIL) | `0.1980` | **+23.53%** |
| **Pooled Amplitude** | `0.16719` | `1.08145` (FAIL) | `0.2380` | **+29.75%** |
| **Pooled Temporal** | `0.13525` | `0.40441` (FAIL) | `0.2380` | **+43.17%** |
| **Pooled Connectivity** | `0.03223` | `0.28454` (FAIL) | `0.0520` | **+38.02%** |
| **Pooled Echo** | `0.13143` | `1.27550` (FAIL) | `0.2060` | **+36.20%** |
| **Pooled Peak-frame** | `0.22183` | `1.51424` (FAIL) | `0.3570` | **+37.86%** |
| **Worst-Regime BOLD** (`loss` / `combined` for `ctrl6`) | `0.20124` | `1.28569` (FAIL) | `0.2400` | **+16.15%** |
| **Worst-Regime Amplitude** (`loss` / `combined` for `ctrl6`) | `0.22451` | `1.58020` (FAIL) | `0.2780` | **+19.24%** |
| **Worst-Regime Temporal** (`loss` / `combined` for `ctrl6`) | `0.15748` | `0.58837` (FAIL) | `0.2490` | **+36.76%** |
| **Worst-Regime Connectivity** (`loss` / `combined` for `ctrl6`) | `0.03996` | `0.41159` (FAIL) | `0.0556` | **+28.14%** |
| **Worst-Regime Echo** (`loss` / `combined` for `ctrl6`) | `0.16312` | `1.98591` (FAIL) | `0.2225` | **+26.69%** |
| **Worst-Regime Peak-frame** (`loss` / `combined` for `ctrl6`) | `0.32597` | `2.46279` (FAIL) | `0.3930` | **+17.06%** |

### Per-Regime Oracle Breakdown (96 Clips × 6 Regimes = 576 Scored Clips)

| Regime | BOLD (`<=0.240`) | Amplitude (`<=0.278`) | Temporal (`<=0.249`) | Connectivity (`<=0.0556`) | Echo (`<=0.2225`) | Peak-frame (`<=0.393`) |
|---|---:|---:|---:|---:|---:|---:|
| `excitation` | `0.12993` | `0.13247` | `0.12341` | `0.02940` | `0.11162` | `0.18042` |
| `leakage` | `0.14457` | `0.15768` | `0.13143` | `0.03138` | `0.12918` | `0.20078` |
| `motion` | `0.12449` | `0.14434` | `0.12025` | `0.02993` | `0.11368` | `0.18149` |
| `receiver` | `0.13850` | `0.15597` | `0.12735` | `0.02628` | `0.12273` | `0.19236` |
| `loss` | `0.20124` | `0.22451` | `0.15748` | `0.03996` | `0.16312` | `0.32597` |
| `combined` | `0.16969` | `0.18819` | `0.15157` | `0.03644` | `0.14824` | `0.24996` |

## 5. Docker Hygiene & Verdict
- Verified `bmebench-b-bme-142-naturebiomed-towards-a-general-pur:verify` removed (`docker rmi -f`), zero stray `bme-142` verification images or containers remain, and zero `__pycache__` / `*.pyc` files exist anywhere under `tasks/bme-142-naturebiomed-towards-a-general-pur/`.
- **Verdict**: `ready_for_c` — All 3 Role C Round 2 defects are completely resolved, with clean Day-1 anonymity, verified Round 2 wrong-control discrimination (`6/6` failed including archived Round 1 winning strategy and 2 strong competent baselines), fresh native Harbor `oracle = 1.0` (`70/70`, `143.476 s`, `8.36×` timeout margin, `16.15%–43.17%` headroom) and `nop = 0.0`, and clean Docker hygiene.
