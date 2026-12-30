# Role B Blind Independent Verification Report (Round 2)

- **Task ID**: `bme-233-bioinformati-faster-inference-of-c`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only offline demographic SFS ODE + tangent-space cache)
- **Verdict**: `ready_for_c`

---

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity

1. **Blind Design**: All 7 verifier families and the independent ODE/replay reference solver were designed and implemented solely from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before touching `solution/`.
2. **Public Integrity & Zero Provenance Leaks**:
   - All 9 public files match the SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.
   - Regex scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` found zero paper/author/venue/DOI/arXiv/GitHub leaks and zero local usernames/hostnames/internal paths/mirror URLs.
   - `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default `root` user and `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
3. **Real-BME-Systems Authenticity**:
   - Candidate modules (`sfs/migration.py` and `sfs/lift.py`) integrate directly with the upstream finite-sample two-population SFS moment-closure sparse operators (`sfs/operators.py`: `_drift`, `_migration`, `_mutation`, `_jackknife`, `_jackknife0`, `_ibis`, `_downsample`).
   - Mathematically verified consistency of `CONTRACT.md`: survival conservation (`1^T(H[c] - T_ref[c]) = 0`) and ancestral split standing variation (`(H[c] - T_ref[c])w = 0`) hold jointly with weighted calibration and weighted gauge whenever `U` spans `{D[c]^{-2} 1}_{c=0..4} ∪ {T[0]w}` (6 vectors) and `V` spans `{E[c]^{-2} w}_{c=0..4} ∪ {T[0]^T 1}` (6 vectors), leaving `r - 6 >= 2` free orthonormal directions to optimize the coupled 6-occurrence pulse replay.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh`, `tests/grade.py`)

- **Harbor 0.28.0 Native Main-Container Layout**: Only `tests/test.sh` and `tests/grade.py` (`chmod +x`, no `tests/Dockerfile`). `test.sh` enforces a 580 s computation timeout inside the 600 s verifier timeout, caps BLAS/OpenMP/PyTorch threads to 2, cleans temporary directories via `trap cleanup EXIT`, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/timeout.
- **Fresh Isolated Execution**: Copies only `/workspace/sfs/migration.py`, `/workspace/sfs/lift.py`, and SHA-256-verified `sfs/__init__.py` and `sfs/operators.py` into a fresh `mkdtemp` directory and imports strictly from there.
- **Independent Reference Solver**: Adaptive `scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-13, atol=1e-15)` paired with complex-step differentiation (`h = 1e-30`) for exact machine-precision log-parameter sensitivities (`T` and `F`), independently cross-checked against 4th-order Gauss-Legendre Magnus integration.

### Hidden Test Families (7 Families, 65 Mandatory Checks)

| Family | Checks | Scope & Invariants |
|---|---:|---|
| `F1_integrity_and_hygiene` | 4 | Regular-file & non-starter digest checks on `migration.py` / `lift.py`; byte-identical SHA-256 pinning of `__init__.py` & `operators.py`; isolated fresh import; repeat-call determinism after intervening calls (`<= 1e-12`); BLAS/OpenMP pool cap (`<= 2` threads via `threadpoolctl`), active Python threads (`<= 2`), peak RSS (`<= 3 GiB`), runtime (`<= 580 s`). |
| `F2_anti_bypass_scaled_operators` | 4 | Direct `lift_cm(aux, epochs)` calls on `(4,4)` and `(4,5)` with scaled sparse operators: `aux["mut"] * 2.3` (2 cases) and `aux["drift"]["A"] * 1.37` + both `A→B` migration terms `* 0.63` (scaling factor `0` in one case and factor `1` in another). Verifies `T, F` within `2e-8 * (1 + |ref|)` and bit-exact input immutability. |
| `F3_ode_and_sensitivity_accuracy` | 4 | Multi-regime boundary/extreme ODE stress cases: `(4,4) r=8` 1-epoch minimum duration `dt=50`; `(10,4) r=14` 5-epoch discontinuous extreme jumps (`N: 800↔20000`, `m: 1e-6↔6e-4`); `(10,10) r=18` max grid `dt_total=3000` with `k=12` probes; `(5,9) r=12` steep exponential 3-epoch. Verifies `T, F, P, Q <= 2e-8 * (1 + |ref|)`, direct vs wrapped `F <= 1e-12`, and input immutability. |
| `F4_cache_algebra_gauge_and_calibration` | 18 | Verified across all 4 boundary wrapped calls, 2 direct `pack(T_ref, F_ref, ns, rank)` calls (`(4,5) r=9`, `(8,6) r=16`), and all 12 replay histories: exact float64 shapes/finiteness, `||U^T U - I||_∞ <= 1e-8`, `||V^T V - I||_∞ <= 1e-8`, `σ_min(C[0]) >= 1e-8`, weighted gauge `||U^T D[c]^2 L[c-1]||_∞ <= 1e-8`, `||V^T E[c]^2 R[c-1]||_∞ <= 1e-8`, and weighted calibration `||D[c](H[c] - Z_c)E[c]||_∞ <= 2e-8`. |
| `F5_boundary_conservation_and_split_variation` | 18 | Verified across all 18 wrapped and direct cache calls: surviving segregating mass conservation `max_{c,j} |∑_i (H[c,i,j] - T_ref[c,i,j])| <= 2e-8` and ancestral population-split standing variation `max_{c,i} |[(H[c] - T_ref[c])w]_i| <= 2e-8`. |
| `F6_replay_per_history_locks` | 12 | 12 distinct multi-epoch (2–5 epochs) demographic histories across `(6,6) r=16`, `(7,5) r=15`, `(4,8) r=15`, `(6,7) r=18` (3 per regime) testing alternating bottlenecks/expansions, asymmetric migration reversals, island models, and 5-epoch discontinuous waves across 6 pulse-coupled occurrences and 4 cross-occurrence pairs `(1,3),(2,4),(3,2),(4,1)`. |
| `F7_replay_pooled_locks` | 5 | Unweighted arithmetic mean across all 12 histories on each of the 5 axes against `[1.04, 1.42, 1.77, 0.47, 0.94]`. |

---

## 3. Wrong-Control Discrimination Matrix (10/10 Failed `0.0`)

All private wrong controls live under `authoring/bme-233-bioinformati-faster-inference-of-c/b-controls/r2/` (never inside `tasks/`). Every control was executed inside `bmebench-b-bme-233-bioinformati-faster-inference-of-c:verify` (`--cpus=2`) against the exact final frozen `tests/test.sh`:

| Control | Description | Reward | Pass/Total | F1 | F2 | F3 | F4 | F5 | F6 | F7 | Pooled Ratios (`I0 / Ig / Iuv / M0g / Muv`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `c1_nop` | Untouched starter workspace | `0.0` | `2/60` | 2/3 | 0/4 | 0/4 | 0/18 | 0/18 | 0/12 | 0/1 | N/A |
| `c2_standalone_bypass` | Rebuilds operators internally, ignoring `aux` | `0.0` | `44/65` | 4/4 | **0/4** | 4/4 | 18/18 | 18/18 | 0/12 | 0/5 | `2.44x / 9.39x / 9.76x / 11.09x / 4.87x` |
| `c3_no_conservation` | Weighted SVD + exact gauge/calib, drops 6 boundary vectors | `0.0` | `31/65` | 4/4 | 4/4 | 4/4 | 18/18 | **0/18** | 0/12 | 1/5 | `0.28x / 16.30x / 25.29x / 10.05x / 9.76x` |
| `c4_strong_single_interval` | **Strong baseline A**: exact ODE + conservation + gauge/calib + 5-channel/5-panel single-interval L-BFGS | `0.0` | `48/65` | 4/4 | 4/4 | 4/4 | 18/18 | 18/18 | **0/12** | **0/5** | `2.44x / 9.39x / 9.76x / 11.09x / 4.87x` |
| `c5_strong_myopic2` | **Strong baseline B**: exact ODE + conservation + gauge/calib + 2-step myopic pulse replay L-BFGS (`n=1,2`) | `0.0` | `48/65` | 4/4 | 4/4 | 4/4 | 18/18 | 18/18 | **0/12** | **0/5** | `1.73x / 14.72x / 6.75x / 3.93x / 2.19x` |
| `c6_strong_inherited_only` | **Strong baseline C**: exact ODE + conservation + gauge/calib + full 6-occurrence `A_n`-only L-BFGS (decoupled from `P_n`) | `0.0` | `49/65` | 4/4 | 4/4 | 4/4 | 18/18 | 18/18 | **0/12** | **1/5** | `0.71x / 1.30x / 1.23x / 7.16x / 3.65x` |
| `c7_r1_winner_archived` | Archived Round 1 winning strategy (`r1_winner`) | `0.0` | `31/65` | 4/4 | 4/4 | 4/4 | 18/18 | **0/18** | **0/12** | **1/5** | `0.31x / 1.55x / 7.75x / 3.95x / 7.30x` |
| `c8_r0_winner_archived` | Archived Round 0 winning strategy (`r0_winner`) | `0.0` | `30/65` | 4/4 | 4/4 | 4/4 | 18/18 | **0/18** | **0/12** | **0/5** | `3.23x / 12.76x / 8.32x / 19.11x / 17.54x` |
| `c9_first_order_decoupled` | Exact conservation + first-order replay (ignores `uv` interactions) | `0.0` | `51/65` | 4/4 | 4/4 | 4/4 | 18/18 | 18/18 | **0/12** | **3/5** | `0.55x / 0.55x / 8.88x / 0.55x / 4.25x` |
| `c10_role_a_strong_baseline` | Role A strong competent baseline | `0.0` | `48/65` | 4/4 | 4/4 | 4/4 | 18/18 | 18/18 | **0/12** | **0/5** | `1.95x / 9.96x / 5.74x / 3.31x / 2.55x` |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker` (zero exceptions on both runs):

- **`oracle`**: `reward = 1.0`, `65/65` checks passed, `0` exceptions, verify runtime `59.596 s` (`verifier.timeout_sec = 600.0 s` = `10.1×` oracle verify time), peak RSS `282.7 MiB` (`<= 3072 MiB`).
- **`nop`**: `reward = 0.0`, `2/60` checks passed, `0` exceptions, verify runtime `13.344 s`, peak RSS `207.04 MiB`.

### Oracle Pooled SLA Headroom (All 5 Binding Axes in 18.4%–19.0% Sweet Spot)

| Axis | Oracle Pooled Score | Contract Limit | Ratio | Headroom |
|---|---:|---:|---:|---:|
| Inherited level (`I_0`) | `0.8425` | `1.0400` | `0.810` | `19.0%` |
| Inherited gradients (`I_u, I_v`) | `1.1590` | `1.4200` | `0.816` | `18.4%` |
| Inherited interaction (`I_uv`) | `1.4447` | `1.7700` | `0.816` | `18.4%` |
| Mutation level & gradients (`M_0, M_u, M_v`) | `0.3822` | `0.4700` | `0.813` | `18.7%` |
| Mutation interaction (`M_uv`) | `0.7661` | `0.9400` | `0.815` | `18.5%` |

### Oracle Per-History Headroom (All 12 Histories >= 19.7%)

| History | Counts | Rank | Max Ratio | Headroom |
|---|---|---:|---:|---:|
| `replay_66_two_epoch_swap` | `(6,6)` | 16 | `0.766` | `23.4%` |
| `replay_66_three_epoch_asymmetric` | `(6,6)` | 16 | `0.754` | `24.6%` |
| `replay_66_five_epoch_oscillating` | `(6,6)` | 16 | `0.738` | `26.2%` |
| `replay_75_two_epoch_divergent` | `(7,5)` | 15 | `0.802` | `19.8%` |
| `replay_75_four_epoch_bottleneck` | `(7,5)` | 15 | `0.684` | `31.6%` |
| `replay_75_three_epoch_reversal` | `(7,5)` | 15 | `0.735` | `26.5%` |
| `replay_48_two_epoch_island` | `(4,8)` | 15 | `0.803` | `19.7%` |
| `replay_48_three_epoch_expansion` | `(4,8)` | 15 | `0.750` | `25.0%` |
| `replay_48_five_epoch_discontinuous` | `(4,8)` | 15 | `0.724` | `27.6%` |
| `replay_67_two_epoch_balanced` | `(6,7)` | 18 | `0.753` | `24.7%` |
| `replay_67_four_epoch_pulses` | `(6,7)` | 18 | `0.735` | `26.5%` |
| `replay_67_three_epoch_reconnect` | `(6,7)` | 18 | `0.747` | `25.3%` |

Temporary image `bmebench-b-bme-233-bioinformati-faster-inference-of-c:verify` has been removed and zero orphaned containers remain.
