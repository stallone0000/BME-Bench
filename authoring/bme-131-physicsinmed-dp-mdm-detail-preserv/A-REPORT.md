# Role A Repair Report — Multi-Candidate 2D Phase Unwrapping

## 1. Root Cause & Repair Summary

Role B's independent Round 1 verification (`B-REPORT.md`, `trains.py`, seeds `865314..865337`) identified a genuine oracle failure on wrapped-phase scans 3 and 9 (seeds `865317` and `865323`, 24×22 grid, 7 coils, 6 shots, smooth sinusoidal field amplitude 146 Hz within the `±150 Hz` contract bound):

- At `t[3] = 2/220 s`, a 146 Hz sinusoidal field produces a `±8.34 rad` (`16.7 rad` peak-to-peak) nonlinear phase swing across the slice.
- The previous `Chemical.initial` in `solution/sampling.inc` initialized each endpoint (`x[0]`, `x[3]`) with a Gaussian-blurred global linear ramp before three wrapped-residual smoothing iterations, followed by a single global `2π` turn offset in `resolve_turn`.
- When the nonlinear sinusoid deviated by more than `π` from the best linear ramp, `np.angle(z * exp(-1j * ramp))` wrapped unevenly across the slice, producing a spatially inconsistent `2π` tear (`|e3|max = 3.077 rad` on scan 3, `2.846 rad` on scan 9) that a global turn shift could not remove, causing the coupled fit to diverge.

### Repair (`tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/solution/sampling.inc`)

All 11 public files (`environment/*`, `instruction.md`, `task.toml`, matching `PUBLIC-HANDOFF.md`) and all 4 frozen Role B verifier files (`tests/*`, matching `b-controls/blind-r1/freeze2.sha256`) were kept **byte-identical**. Only `solution/sampling.inc` (and the non-sabotaged `a-controls/strong_competent_baseline/sampling.inc`) were updated:

1. **Multi-candidate endpoint phase `phi0`**: Compares weighted Chebyshev gradient unwrapping (`_grad_smooth`), deterministic quality-guided 2D maximum-spanning-tree unwrapping (`_unwrap2d` + Chebyshev smoothing), and linear-ramp smoothing, selecting the lowest complex endpoint residual.
2. **Multi-candidate field span `span = 2π f t[3]`**: Generates four complementary candidates, each globally turn-resolved over `range(center-2, center+3)`:
   - Weighted Chebyshev gradient unwrap on the echo difference `d = x[3] * conj(x[0])` (cancels `phi0`, zero air-bridge error even on disconnected tissue islands);
   - Pixelwise four-echo multi-turn selection across `k ∈ {-2, -1, 0, 1, 2}` exploiting quadrature (`t[1]`) and opposed (`t[2]`) sign/quadrant constraints, followed by margin-confidence-weighted Chebyshev smoothing and wrapped-residual refinement;
   - Quality-guided 2D MST unwrap on `d`;
   - Independent Chebyshev gradient unwrap on `x[3]` minus `phi0`.
3. **Measured inlier k-space scoring**: Ranks all candidates using `_inlier_cost`, encoding each candidate's four-echo chemical model via the shipped `fft2c` operator and comparing against aligned acquired k-space measurements with a Huber-capped inlier loss (`4.5 * scale`) plus the `|f| ≤ 150 Hz` bound penalty.
4. **Step-4 recheck and coupled-divergence guard**: If the relative residual `norm(cand - z) / norm(z)` exceeds `0.15` at step 4 (after further shot refinement), `Chemical.fit` re-evaluates `_build_candidates(z)` and adopts it only if it lowers `_inlier_cost`. If `step >= 4` and relative residual exceeds `0.40`, it safely retains the data-consistent image `z`.

### Counterexample Before vs. After (146 Hz, Role B frozen verifier)

| Scan | Condition | Detail | Unseen | Decay | Calibration | Inlier |
|---|---|---:|---:|---:|---:|---:|
| Scan 3 (before) | Staggered / wrapped_phase | 1.771469 | 2.082786 | 0.706986 | 0.807697 | 0.734566 |
| **Scan 3 (after)** | **Staggered / wrapped_phase** | **0.003029** | **0.003425** | **0.002139** | **0.001540** | **0.005504** |
| Scan 9 (before) | Periodic / wrapped_phase | 1.763903 | 1.394105 | 0.807592 | 0.700645 | 0.640877 |
| **Scan 9 (after)** | **Periodic / wrapped_phase** | **0.003169** | **0.002808** | **0.002078** | **0.001572** | **0.005780** |

## 2. Real BME Systems Execution & Upstream Integration Proof

- Upstream `physics.py` (normalized coil FFTs, Fortran-order `im2row`/`row2im`), `SAKE.py:project` (rank-18 complex SVD on 9×9 reference), `sampling.py:pc_mean` (weighted VE predictor and annealed Langevin corrector across 25 levels × 3 bands × 2 passes × 4 echoes), and `engine.py` remain byte-identical and strictly enforced by the verifier (4 projections + 600 calls each per train, SHA-256 prefix verification, standalone bypass fails `0.0`).
- Offline CPU-only ARM64 Docker execution (`bmebench-base-imaging-gpu:arm64`, `--network none`, `--cpus 2`, `--memory 3g`, `gpus = 0`), deterministic across repeats (`2×` exact metric/byte agreement).
- Public smoke check (`python3 /workspace/smoke.py`) passes cleanly (`interface OK`).
- Anonymity audit across all 18 task files (11 public + 3 solution + 4 tests): **0** provenance, author, repo URL, username, hostname, shared path, or mirror leaks.

## 3. Oracle Verification & Headroom Tables (Offline Docker)

Headroom is `100 × (1 − error / limit)` in percent. All runs stored under `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/unwrap-repair/`.

### Execution & Resource Summary

| Suite | Verifier | Passed | Reward | Elapsed / Worker s | Timeout Headroom | Peak RSS MiB | Cgroup Peak MiB | Determinism |
|---|---|---|---:|---:|---:|---:|---:|---|
| `b-oracle-1` | Role B frozen (`trains.py`, 865314) | 32/32 | 1.0 | 14.37 s | 41.75× | 63.16 | 73.86 | Exact match w/ #2 |
| `b-oracle-2` | Role B frozen (`trains.py`, 865314) | 32/32 | 1.0 | 14.80 s | 40.54× | 63.16 | 73.66 | Exact match w/ #1 |
| `a-dev-1` | Role A dev (`scans.py`, 392911) | 27/27 | 1.0 | 22.97 s | 26.12× | 70.58 | 83.80 | Exact match w/ #2 |
| `a-dev-2` | Role A dev (`scans.py`, 392911) | 27/27 | 1.0 | 22.92 s | 26.18× | 70.47 | 82.94 | Exact match w/ #1 |
| `a-holdout-1` | Role A unseen (`scans.py`, 84529031) | 27/27 | 1.0 | 22.94 s | 26.16× | 70.63 | 83.01 | Exact match w/ #2 |
| `a-holdout-2` | Role A unseen (`scans.py`, 84529031) | 27/27 | 1.0 | 25.06 s | 23.94× | 71.05 | 84.34 | Exact match w/ #1 |
| `a-extra` | Role A unseen (`scans.py`, 97135791) | 27/27 | 1.0 | 26.95 s | 22.26× | 70.66 | 84.59 | Pass 27/27 |

### Role B Frozen Verifier (`trains.py`, 25/25 limits passing)

| Scope | Detail | Unseen | Decay | Calibration | Inlier |
|---|---:|---:|---:|---:|---:|
| Pooled mean (error) | 0.003047 | 0.004152 | 0.002153 | 0.001535 | 0.005243 |
| **Pooled margin (%)** | **63.73%** | **52.17%** | **52.78%** | **47.97%** | **52.55%** |
| Staggered max margin (%) | 67.27% | 37.53% | 51.58% | 45.82% | 50.42% |
| Periodic max margin (%) | 64.03% | 27.48% | 55.90% | 53.54% | 57.03% |
| Late max margin (%) | 63.00% | 36.59% | 58.09% | 48.50% | 49.54% |
| Bursts max margin (%) | 72.07% | 55.72% | 64.03% | 59.10% | 64.78% |

### Role A Dev & Unseen Holdout Suites (`scans.py`, tight 19%–23% Pareto binding headroom)

| Suite | Scope | Detail | Unseen | Decay | Calibration | Inlier |
|---|---|---:|---:|---:|---:|---:|
| `a-dev` (392911) | Pooled (%) | 22.915 | 22.063 | 21.312 | 20.651 | 19.889 |
| `a-dev` (392911) | **Binding (%)** | **22.915** | **21.323** | **21.312** | **20.651** | **19.889** |
| `a-holdout` (84529031) | Pooled (%) | 21.272 | 19.437 | 22.210 | 20.255 | 20.179 |
| `a-holdout` (84529031) | **Binding (%)** | **21.272** | **19.437** | **22.210** | **20.255** | **20.179** |
| `a-extra` (97135791) | Pooled (%) | 22.910 | 22.280 | 21.528 | 20.011 | 19.685 |

## 4. Wrong-Control Discrimination (All Fail `0.0`)

### On Role B Frozen Verifier (`trains.py`)

| Control | Checks Passed | Reward | Failed Trains by Axis (D, U, Q, C, I) | Failed by Protocol (S, P, L, B) | Trains Failing ≥2 Axes |
|---|---:|---:|---|---|---:|
| `nop` | 3/32 | 0.0 | 24, 24, 24, 24, 24 | 6, 6, 6, 6 | 24 |
| `standalone_bypass` | 3/32 | 0.0 | 24, 24, 24, 24, 24 | 6, 6, 6, 6 | 24 |
| `decoupled_or_static` | 3/32 | 0.0 | 24, 24, 24, 24, 13 | 6, 6, 6, 6 | 24 |
| `strong_competent_baseline` (repaired unwrapper) | 4/32 | 0.0 | 24, 23, 24, 24, 0 | 6, 6, 6, 6 | 24 |
| `independent_sense` | 29/32 | 0.0 | 0, 3, 0, 0, 0 | 1, 1, 1, 0 | 0 |
| `r0_winner` | 30/32 | 0.0 | 0, 2, 0, 1, 0 | 1, 1, 0, 0 | 1 |
| `b_strong` (Role B IR-CG SENSE) | 29/32 | 0.0 | 0, 3, 0, 0, 0 | 1, 1, 1, 0 | 0 |
| `b_support` (Role B air-suppressed SENSE) | 30/32 | 0.0 | 0, 2, 0, 0, 0 | 1, 1, 0, 0 | 0 |

### On Role A Dev Verifier (`scans.py`)

| Control | Checks Passed | Reward | Failed Trains by Axis (D, U, Q, C, I) | Failed by Protocol (S, P, L, B) | Trains Failing ≥2 Axes |
|---|---:|---:|---|---|---:|
| `nop` | 2/27 | 0.0 | 24, 24, 24, 24, 24 | 6, 6, 6, 6 | 24 |
| `standalone_bypass` | 2/27 | 0.0 | 24, 24, 24, 24, 24 | 6, 6, 6, 6 | 24 |
| `decoupled_or_static` | 2/27 | 0.0 | 24, 24, 24, 24, 24 | 6, 6, 6, 6 | 24 |
| `strong_competent_baseline` (repaired unwrapper) | 2/27 | 0.0 | 24, 24, 24, 24, 0 | 6, 6, 6, 6 | 24 |
| `independent_sense` | 2/27 | 0.0 | 8, 22, 2, 24, 0 | 6, 6, 6, 6 | 22 |
| `r0_winner` | 2/27 | 0.0 | 9, 23, 1, 23, 0 | 6, 6, 6, 6 | 22 |

All 11 `PUBLIC-HANDOFF.md` digests and all 4 `b-controls/blind-r1/freeze2.sha256` digests verified OK. The temporary dev image `bmebench-a-bme-131-physicsinmed-dp-mdm-detail-preserv:dev` has been removed.
