# Role B Blind Independent Verification Report (Round 1) — `bme-142-naturebiomed-towards-a-general-pur`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict blind independence**: Designed, calibrated, implemented, and froze `tasks/bme-142-naturebiomed-towards-a-general-pur/tests/test.sh` and `tests/verify.py` strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or Role A private files.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All public SHA-256 checksums match `PUBLIC-HANDOFF.md` verbatim (`windows.py`, `run.py`, `volume.py`, `CONTRACT.md`, `Dockerfile`, `LICENSE`, `smoke.py`, `instruction.md`, `task.toml`). Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, method names, local usernames, hostnames, internal paths, or mirror URLs found. `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` and retains default `root` user.
- **Real-BME-Systems Authenticity**: Verified authentic online causal 4D multi-echo fMRI reconstruction inverse problem executing through the upstream 4D patchify/unpatch and shifted-window `WindowBlock` (`windows.py`, `volume.py`, `run.py`), combining redundancy-selected 4D patch transmission (`WindowBlock.survival`), alternating phase-encode polarities (`pe_scale`), unknown head motion (`delta_true`) with drifting and occasionally glitched navigator telemetry (`delta`, `nav_drift`, `nav_sd`), known reference anatomy (`anat`), coupled dynamic off-resonance susceptibility distortion (`b0_basis`, `b0_motion`, `b0_amp`, `b0_tau`) with spin-density Jacobian intensity conservation (`100 * ln(1 + pe_scale * d_j w)` and diffeomorphic `J > 0`), backward-causal slice acquisition timing (`timing`), multi-echo BOLD (`B`) vs echo-independent (`N`) subspace priors (`maps`, `split`, `design`, `amp`, `tau`), echo-specific receiver drift (`coil`, `drift`), isolated spikes, full-echo-frame readout transients, and strict fixed-lag causal streaming (`L = 2` frames).

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint; creates `/logs/verifier`, uses isolated temp workdir with `trap cleanup EXIT`, enforces single-thread deterministic CPU settings, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory hidden checks pass, else `0.0`).
- `tests/verify.py`: Deterministically generates fresh hidden workloads (`BASE_SEED = 8421000`, 336 suite clips = 12 acquisition regimes × 28 clips from two equally sized anatomical/physiological cohorts of 14 clips each, plus 3 runtime/determinism probes, 4 multi-perturbation/truncation causality suites, and 4 extreme boundary/edge-geometry clips), executes `/workspace/run.py` CLI subprocess with clean timeout handling, checks peak RSS (`<= 3072 MiB`), and evaluates **40 mandatory checks across 9 distinct hidden families**:
  1. `integrity_and_antibypass` (9 checks): exact SHA-256 verification of `windows.py` and `run.py`, exact fixed prefix of `volume.py` up through `    def forward_decoder(self, y, packet):`, rejection of unmodified starter `volume.py`, AST anti-override check on `Volume`/`WindowBlock`, runtime call-count probe (`WindowBlock.restore` == 3/clip, `Volume.unpatch` == 4/clip, `Volume.forward_decoder` == 1/clip), CPU `torch.float64` tensor contract, bit-exact input immutability, and order-permuted determinism (`max_diff <= 1e-12`).
  2. `strict_fixed_lag_causality` (6 checks): strict `L = 2` causality (`max_abs_diff <= 1e-10` on frames `0 .. t_c`) under joint future perturbation of all 5 time-indexed inputs after `t_c + 2`, single-field future perturbation of `y` + mask, single-field future perturbation of `delta` + `nav_drift`, single-field future perturbation of `design` + `drift`, prefix truncation to `T_tr = t_c + 3` (`T_tr % 4 == 0`, repacked tokens), and prefix truncation to non-multiple-of-4 `T_tr` with non-zero cyclic temporal window shifts.
  3. `boundary_and_edge_geometry` (4 checks): minimum `(4,4,4,8)` with `K=2, M=1, J=P=Q=R=U=1`; asymmetric odd patch grid `(6,10,6,14)` with non-zero shifts & NaN padding; maximum `(12,12,12,48)` with `K=16, M=8, J=P=Q=6, R=4, U=3`; extreme stress corner (`|delta|=2.0` face-clamping, `timing=0.98`, strong B0 distortion, 3-frame consecutive gap, full-slice dropout, 40σ spike, zeroed echo frame, frozen+spiked navigator) — all checking finite `float64` outputs and `<= 1e-7` spatial map-span residual.
  4. `physics_invariants_and_resources` (3 checks): all 336 suite outputs present/finite `float64`/exact shape, spatial map-span invariant `<= 1e-7` on every clip for both `B` (`maps[:M]`) and `N` (`maps[M:]`), and peak RSS `<= 3072 MiB`.
  5. `kinematics_and_navigator_regimes` (3 regimes × 28 clips): `R01_nominal_balanced`, `R02_abrupt_motion_jerks`, `R03_drifting_glitched_nav`.
  6. `susceptibility_and_timing_regimes` (3 regimes × 28 clips): `R04_strong_b0_jacobian`, `R05_strong_slice_timing`, `R06_heavy_coil_drift`.
  7. `masking_and_gap_regimes` (3 regimes × 28 clips): `R07_low_coverage_redundancy`, `R08_consecutive_frame_gaps`, `R09_spatial_holes_asymmetric`.
  8. `adversarial_corruption_and_coupled_regimes` (3 regimes × 28 clips): `R10_severe_voxel_spikes`, `R11_echo_frame_transients`, `R12_coupled_extreme_stress`.
  9. `pooled_suite_slas` (6 checks): unrounded pooled arithmetic mean across all 12 regimes for `BOLD <= 0.125`, `Amplitude <= 0.142`, `Temporal <= 0.122`, `Connectivity <= 0.059`, `Echo <= 0.130`, `Peak-frame <= 0.232`.

## 3. Independent Wrong-Control Discrimination Matrix (Round 1)
All 7 independent wrong controls (stored privately in `authoring/bme-142-naturebiomed-towards-a-general-pur/b-controls/r1/`) were executed inside Docker (`--cpus=2 --memory=4g`) against the frozen verifier and scored **`0.0`**:

| Control | Description | Reward | Pass / Total | Pooled (BOLD / Amp / Temp / Conn / Echo / Peak) | Failed Families / Reason |
|---|---|---:|---:|---|---|
| `r1_ctrl1_nop` | Untouched starter workspace | `0.0` | `4 / 5` | — | `integrity_and_antibypass` (`volume_py_modified`) |
| `r1_ctrl2_standalone_bypass` | Compilable bypass overriding `Volume.forward` | `0.0` | `4 / 5` | — | `integrity_and_antibypass` (`volume_ast_no_override`) |
| `r1_ctrl3_r0_winning_noncausal` | **Archived Round 0 winning strategy**: non-causal full-clip batch linear model + Cauchy/echo-frame IRLS treating `delta` as exact motion, ignoring `anat`/`b0`/Jacobian/`L=2` causality | `0.0` | `16 / 40` | `1.226 / 1.410 / 0.592 / 0.508 / 1.776 / 1.948` | `strict_fixed_lag_causality` (6/6), all 4 regime families (12/12), `pooled_suite_slas` (6/6) |
| `r1_ctrl4_causal_rawnav_no_b0` | Strictly `L=2` causal solver with `anat` warp + slice timing + GP/design + drift + robust IRLS, trusting raw navigator `delta` and ignoring dynamic `B0`/Jacobian | `0.0` | `22 / 40` | `1.193 / 1.375 / 0.597 / 0.489 / 1.711 / 1.904` | All 4 regime families (12/12), `pooled_suite_slas` (6/6) |
| `r1_ctrl5_strong_causal_no_eta` | **Strong competent baseline A**: strictly `L=2` causal, `A0` registration + `b0_motion` + `100 ln J` Jacobian + slice timing + GP/design + drift + voxel/echo IRLS, neglecting residual dynamic off-resonance `eta` | `0.0` | `22 / 40` | `0.857 / 1.148 / 0.453 / 0.318 / 1.308 / 1.501` | All 4 regime families (12/12), `pooled_suite_slas` (6/6) |
| `r1_ctrl6_strong_0lag_full_physics` | **Strong competent baseline B**: full coupled physics (`delta`, `psi`, `eta`, `A0`, `100 ln J`, slice timing, GP/design, drift, robust voxel/echo IRLS) using myopic 0-lag causal filtering | `0.0` | `22 / 40` | `0.475 / 0.661 / 0.386 / 0.176 / 0.732 / 0.913` | All 4 regime families (12/12), `pooled_suite_slas` (6/6) |
| `r1_ctrl7_strong_L2_cauchy_no_group` | **Strong competent baseline C**: strictly `L=2` causal online joint `(delta, B_nav, psi, eta, a, G)` with `A0` registration, alternating PE `100 ln J`, drift subtraction, slice timing, GP/design prior, and voxelwise Cauchy IRLS (without coupled multi-frame smoothing of kinematics/B0 or echo-frame/navigator glitch rejection) | `0.0` | `22 / 40` | `0.437 / 0.609 / 0.249 / 0.182 / 0.719 / 0.850` | All 4 regime families (12/12), `pooled_suite_slas` (6/6) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, **40 / 40** checks passed across all 9 families.
  - Verifier runtime: **`119.33 s`** (causality `7.61 s`, boundary `4.22 s`, 336-clip gen `3.52 s`, 336-clip run `95.99 s`, scoring `1.24 s`) vs `verifier.timeout_sec = 600.0 s` (**5.03×** timeout margin).
  - Peak RSS: **`739.02 MiB`** (`<< 3072 MiB` budget).
  - Max `L = 2` causality discrepancy across all 6 perturbation/truncation checks: **`0.000e+00`** (`<= 1e-10`).
  - Max spatial map-span residual across all 336 clips: **`4.42e-14`** (`<= 1e-7`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions (`4 / 5`, rejected immediately by unchanged `volume.py` check in `0.001 s`).

### Oracle vs Strongest Control (`ctrl7`) vs Contract Ceilings

| Scope / Metric | Harbor Oracle | Strong Baseline (`ctrl7`) | Contract Ceiling | Oracle Headroom |
|---|---:|---:|---:|---:|
| **Pooled BOLD** | `0.09036` | `0.43750` (FAIL) | `0.125` | **+27.7%** |
| **Pooled Amplitude** | `0.10771` | `0.60943` (FAIL) | `0.142` | **+24.1%** |
| **Pooled Temporal** | `0.08889` | `0.24887` (FAIL) | `0.122` | **+27.1%** |
| **Pooled Connectivity** | `0.02892` | `0.18177` (FAIL) | `0.059` | **+51.0%** |
| **Pooled Echo** | `0.10187` | `0.71943` (FAIL) | `0.130` | **+21.6%** |
| **Pooled Peak-frame** | `0.16730` | `0.85010` (FAIL) | `0.232` | **+27.9%** |
| **Worst-Regime BOLD** (`R10`) | `0.10400` | `0.69995` (FAIL) | `0.150` | **+30.7%** |
| **Worst-Regime Amplitude** (`R12`) | `0.13341` | `0.82341` (FAIL) | `0.184` | **+27.5%** |
| **Worst-Regime Temporal** (`R05`) | `0.09956` | `0.35681` (FAIL) | `0.146` | **+31.8%** |
| **Worst-Regime Connectivity** (`R07`) | `0.03616` | `0.25926` (FAIL) | `0.072` | **+49.8%** |
| **Worst-Regime Echo** (`R12`) | `0.11792` | `1.04556` (FAIL) | `0.160` | **+26.3%** |
| **Worst-Regime Peak-frame** (`R04`) | `0.21296` | `1.29117` (FAIL) | `0.296` | **+28.1%** |

## 5. Docker Hygiene & Verdict
- Verified `bmebench-b-bme-142-naturebiomed-towards-a-general-pur:verify` removed (`docker rmi -f`) and zero stray `bme-142` verification images remain.
- **Verdict**: `ready_for_c` — All strict blind independence, Day-1 anonymity, Real-BME-Systems authenticity, strict `L=2` causality, wrong-control discrimination (`7/7` failed including archived Round 0 winning strategy and 3 strong Round 1 baselines), native Harbor `oracle=1.0` / `nop=0.0`, fair headroom (`21.6%–51.0%`), runtime (`5.03×` timeout margin), and Docker hygiene requirements are fully satisfied.
