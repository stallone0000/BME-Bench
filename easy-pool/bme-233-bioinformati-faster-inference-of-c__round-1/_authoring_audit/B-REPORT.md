# Role B Independent Verification Report — `bme-233-bioinformati-faster-inference-of-c` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

All 9 agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/smoke.py`, `environment/sfs/__init__.py`, `environment/sfs/operators.py`, `environment/sfs/migration.py`, `environment/sfs/lift.py`) were inspected strictly before examining `solution/` or any private authoring records:

- **Public Hashes**: Every public file matches `PUBLIC-HANDOFF.md` SHA-256 byte-for-byte.
- **Day-1 Anonymity**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, upstream repository identifiers, local usernames, hostnames, internal paths, or mirror URLs appear in any public file or in `tests/`.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, enforces `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, and runs CPU-only (`CUDA_VISIBLE_DEVICES=""`, `gpus = 0`).
- **Real-BME-Systems Authenticity**: The task operates directly on the real finite-sample two-population site-frequency-spectrum (SFS) continuous-migration ODE operators (`_downsample`, `_drift`, `_migration`, `_mutation`, `_ibis`, `_jackknife0`, `_jackknife`, `lift_cm_aux`) in `sfs/operators.py`. It requires exact integration of log-linear multi-epoch demographic transfer operators and their 4 log-parameter sensitivities (`T`, `F`), plus a reusable rank-$r$ tangent-space compressed event cache `(U, V, C, L, R)` satisfying Euclidean orthonormality, weighted orthogonality gauges, optimal weighted calibration, exact column-sum conservation of surviving segregating mass and its derivatives, and strict 6-occurrence recurrent admixture-pulse replay accuracy across inherited variation, smoothed background contrast, and accumulated mutation.
- **Contract Clarity**: `CONTRACT.md` is unambiguous, self-consistent, and mathematically complete with zero undocumented tie-breaks or hidden traps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The verifier consists of `tests/test.sh` (cleanup trap, 580s timeout guard, crash-safe JSON/reward output), `tests/verify.py`, and pinned starter copies in `tests/_pinned/{__init__.py,operators.py}`.

- **Fresh Isolated Loading**: Copies only `/workspace/sfs/migration.py` and `/workspace/sfs/lift.py` alongside pinned `__init__.py` and `operators.py` into a fresh temporary directory outside `/workspace`, verifying `/workspace/sfs/__init__.py` and `operators.py` are byte-identical to starter and both target modules are regular modified files.
- **Independent Exact Ground Truth**: Computes exact continuous-time `(T_ref, F_ref)` via `scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-13, atol=1e-14)` on the exact coupled tangent ODE constructed from `aux`, cross-checked during design against 4th-order complex-step Magnus integration to `~1e-12` relative accuracy.
- **8 Independent Hidden Families (27 Total Cases)**:
  1. `integrity_and_antibypass` (7 cases): File/hash/regular-file integrity, isolated package loading, runtime entrypoint non-monkey-patching, 4 direct `lift_cm` scaled-factor anti-bypass checks on `(4,4)` and `(4,5)` (mutation matrices scaled by `2.3`, or Pop A drift scaled by `1.37` and both A→B migration terms scaled by `0.63` on both key 0 and key 1), input non-mutation checks on sparse `aux` and arrays, and a direct `pack()` call on verifier-computed `(T_ref, F_ref)` for `(5,6) r=12`.
  2. `exact_dynamics_boundary_and_scale` (4 cases): Hard invariants (`T, F, P, Q <= 2e-8*(1+|ref|)`, orthonormality `<= 1e-8`, `sigma_min(C[0]) >= 1e-8`, weighted gauge `<= 1e-8`, calibration `<= 2e-8`, conservation `<= 2e-8`, non-mutation) across `(4,4)` 1-epoch constant (`r=8, k=1`), `(5,9)` 5-epoch parameter extremes (`dt=50..1100`, `N=800..20000`, `m=1e-6..6e-4`, `r=14, k=7`), `(9,4)` 3-epoch reverse-asymmetric flow (`r=13, k=5`), and max grid `(10,10)` (`d=119, r=18, k=12`).
  3. `determinism_and_repeatability` (2 cases): Repeating `evaluate` on `(5,5) r=11` and `(6,6) r=16` after intervening heterogeneous calls, asserting `<= 1e-12` absolute difference on all 8 returned arrays.
  4. `panel_6x6_r16` (3 cases): 3 distinct multi-epoch demographic histories (2-, 3-, 4-epoch bottlenecks, expansions, migration reversals, and jumps); hard invariants + 6-occurrence admixture-pulse replay `<= 0.445` on all 5 channels.
  5. `panel_7x5_r15` (3 cases): 3 distinct histories (3-, 5-epoch B→A dominance, oscillating bottlenecks, A→B corridor); hard invariants + replay `<= 0.485` on all 5 channels.
  6. `panel_4x8_r15` (3 cases): 3 distinct histories (2-, 3-, 4-epoch asymmetric sizes & recent B expansion); hard invariants + replay `<= 0.780` on all 5 channels.
  7. `panel_6x7_r18` (3 cases): 3 distinct histories (3-, 4-, 5-epoch stiff multi-regime shifts); hard invariants + replay `<= 0.625` on all 5 channels.
  8. `pooled_replay_and_resources` (2 cases): Unweighted 12-history arithmetic mean `<= 0.480` separately per channel (`c=0..4`), plus peak RSS `<= 3 GiB`, BLAS/OpenMP threads `<= 2`, and elapsed compute time `<= 580 s`.

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All controls are stored privately in `authoring/bme-233-bioinformati-faster-inference-of-c/b-controls/` and were executed in isolated 2-CPU containers against the frozen verifier:

| Control | Strategy | Pass / Total | Reward | Pooled Max (Limit 0.480) | Worst Panel Ratios (6x6 / 7x5 / 4x8 / 6x7) | Primary Failure Mode |
|---|---|---:|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | 2 / 27 | **0.0** | N/A | N/A | Starter unchanged; `NotImplementedError` |
| `ctrl2_standalone_bypass` | Rebuilds default operators ignoring passed `aux` + oracle `pack` | 23 / 27 | **0.0** | 0.4013 | 0.345 / 0.391 / 0.642 / 0.488 | Caught on all 4/4 scaled-factor anti-bypass checks |
| `ctrl3_decoupled_naive` | Exact `lift_cm` + weighted `T[0]` SVD with 5-vec conservation & calibration | 14 / 27 | **0.0** | 13.1828 | 9.422 / 10.865 / 30.434 / 25.916 | Fails all 12/12 panel histories & pooled mean (27× limit) |
| `ctrl4_strong_competent` | Exact `lift_cm` + smart conservation + exact calibration/gauge + 100-iter 6-horizon adjoint Riemannian smooth-max descent | 14 / 27 | **0.0** | 3.4883 | 2.439 / 2.525 / 8.673 / 4.033 | Passes all 14 hard invariants; fails all 12/12 panel histories & pooled mean (7.3× limit) |
| `ctrl5_r0_winner` | Archived Round 0 `gpt-6.2-sol medium` winning submission | 9 / 27 | **0.0** | 20.3729 | 22.229 / 19.193 / 26.285 / 28.328 | Fails boundary conservation on all 17 cache checks (`cons ~ 0.04–0.99`) AND all 12/12 panel histories & pooled mean |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

- **`oracle`**: `reward = 1.0`, `27/27` cases passed, `0` Harbor exceptions.
  - Verifier compute time: **`63.405 s`** (`9.46×` below `verifier.timeout_sec = 600.0 s`, well above the `>= 4×` requirement).
  - Total Harbor job runtime: `78 s`.
  - Peak RSS: **`295.79 MiB`** (`< 0.30 GiB` vs `3.0 GiB` limit); max threadpool threads: `2`.
  - Determinism max abs diff across repeated calls: **`0.0`** (vs `1e-12` limit).
- **`nop`**: `reward = 0.0`, `2/27` cases passed, `0` Harbor exceptions (`3.866 s` verifier time, `18 s` total Harbor runtime).

### Oracle Quantitative SLA & Headroom Table

Every binding continuous axis sits cleanly in the `15%–24%` fair headroom sweet spot:

| Binding Axis | Limit | Oracle Worst / Value | Oracle Headroom | `ctrl4_strong_competent` | `ctrl5_r0_winner` |
|---|---:|---:|---:|---:|---:|
| Panel `(6,6)` `r=16` (3 histories) | `0.445` | `0.3450` (`0.3286, 0.3450, 0.3271`) | **+22.5%** | `2.4388` (FAIL) | `22.2291` (FAIL) |
| Panel `(7,5)` `r=15` (3 histories) | `0.485` | `0.3954` (`0.3954, 0.3774, 0.3870`) | **+18.5%** | `2.5251` (FAIL) | `19.1934` (FAIL) |
| Panel `(4,8)` `r=15` (3 histories) | `0.780` | `0.6447` (`0.6447, 0.3689, 0.4642`) | **+17.3%** | `8.6730` (FAIL) | `26.2847` (FAIL) |
| Panel `(6,7)` `r=18` (3 histories) | `0.625` | `0.4893` (`0.4893, 0.3811, 0.3523`) | **+21.7%** | `4.0329` (FAIL) | `28.3277` (FAIL) |
| Pooled 12-History Mean (5 channels) | `0.480` | `0.4020` (`[0.3994, 0.4017, 0.4020, 0.3997, 0.3995]`) | **+16.2%** | `3.4883` (FAIL) | `20.3729` (FAIL) |

## 5. Verdict

**`ready_for_c`**: The task is authentic, leak-free, strictly verified by 27 independent hidden checks across 8 families, rejects all 5 wrong controls (including a full 6-horizon adjoint Riemannian smooth-max strong baseline and the archived Round 0 winning submission) with `0.0`, and passes native Harbor 0.28.0 `oracle = 1.0` / `nop = 0.0` with `16.2%–22.5%` headroom across all binding quantitative axes.
