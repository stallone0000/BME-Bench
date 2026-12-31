# BME-Bench v1.0 — Role B Blind Independent Grader Report (Round 1)

- **Task ID**: `bme-291-medicalimage-physics-informed-grap`
- **Theme / Stack**: `T06_CPS` / `physics-robotics`
- **Verdict**: **`ready_for_c`**
- **Harbor 0.28.0 Double Baseline**: `oracle = 1.0` (0 exceptions, `127.19s` verify time, `67.47 MiB` peak RSS), `nop = 0.0` (0 exceptions, `0.97s` verify time)
- **Wrong Controls Failed**: `6 / 6` (all `reward = 0.0`), including archived Round-0 winning strategy and two strong Round-1 competent baselines

---

## 1. Strict Blind Pre-Check (Step 0)

Inspected only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to designing and freezing `tests/`:

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. All SHA-256 hashes match `PUBLIC-HANDOFF.md` byte-for-byte; zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, symlinks, or archives exist in any agent-visible file.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` and keeps the default root user required by Harbor.
- **Real-BME-Systems Authenticity**: Verified. `main.py` and `transforms/fem.py` preserve the upstream 3D carotid 4D-Flow MRI graph-operator hemodynamics pipeline (`scatter`, `compute_jacobian`, `compute_laplacian`, `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, `compute_momentum_residual`, `rho = 1060`, `mu = 0.004`).
- **Contract Consistency**: `CONTRACT.md` unambiguously specifies coordinates, graph operators, dual-VENC wrapped partial-volume complex signal model with slab beat factors `t[h,a] in [0.75, 1.25]` and unknown slab moving-fraction biases `b[h,a] in [-0.18, 0.18]`, read-only input conventions, physical invariants, diagnostics tolerances, and all 42 accuracy ceilings (`R01`–`R06` + `Pooled`).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented cleanly in `tests/run_verifier.py` and `tests/test.sh` (Harbor 0.28.0 main-container execution, no separate `tests/Dockerfile`, offline CPU only, `trap cleanup EXIT`, `chmod 700 /tests`):

1. **Unprivileged Isolation & Anti-Bypass**:
   - Verifies exact SHA-256 of immutable prefixes up to and including `# --- implementation ---\n` in `main.py` and `transforms/fem.py`, plus full-file SHA-256 of `transforms/__init__.py`, `smoke.py`, and `CONTRACT.md`.
   - Executes all candidate calls inside **one fresh unprivileged `nobody` Python 3 process** (`python3 -B`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONPATH=/workspace`) communicating with the root verifier over dedicated binary IPC pipes (`os.pipe()`), so ground truth never enters the candidate process and `/tests/` is unreadable by the candidate.
   - Detects runtime monkeypatching via bytecode (`__code__.co_code`) verification of all fixed pipeline functions before and after every call.
   - Marks every NumPy array in `data` and `corrected` read-only (`.setflags(write=False)`), enforces zero stdout, monitors peak RSS (`<= 3 GiB`), and enforces the `580s` budget inside the `600s` Harbor verifier timeout.
2. **Independent Exact-Incompressible 3D Carotid Generator**:
   - `K = 25` cross-sections (`dz = 0.001 m`), 60 equal-area four-ring interior nodes (`6 + 12 + 18 + 24`) + 24 lateral wall nodes (`N = 2100`), random per-vessel orientation (`axes`), origin shift, and full node permutation, with authoritative 13-NN `edge_index`.
   - Analytical divergence-free (`div v == 0` everywhere) 3D pipe flows in curved, tapered/stenotic lumens combining blunt axisymmetric (`1-r^2`, `1-r^4`), skewed dipole/quadrupole, and radial-cubic redistribution modes (axial degrees `0..4` + trigonometric variation) with divergence-free swirl, Dean-vortex, quadrupole, and radial streamfunction circulation, exact no-slip wall (`v[wall] = 0`), and exact per-section flux `Q`.
   - Dual-VENC complex partial-volume observations (`venc in [0.30, 0.47]`, `high in [0.85, 1.10]` — both genuinely wrapping), degree-<=2 scanner background `B(p)` with up to `21%` gross static outliers, bimodal slab beat jumps `t[h,a]`, bimodal slab moving-fraction biases `b[h,a]`, up to `15%` magnitude-preserving phase outliers per channel, sparser high-VENC coverage, and random + contiguous blind gaps (`|G| >= 1`).
3. **Six Adversarial Hidden Regimes (`144` independent cases each = `864` scored cases, interleaved) + Stage & Repeat Checks**:
   - `R01`: Nominal curved tapered carotid with dual-VENC wrapping, partial volume, and slab jumps.
   - `R02`: Severe partial-volume wall distortion and large slab moving-fraction bias `b[h,a]` near `±0.18`.
   - `R03`: High-velocity stenotic jet with tight low-VENC (`0.30–0.39 m/s`) multi-period wrapping.
   - `R04`: Strong curvature, Dean secondary circulation, maximal beat jumps (`0.75–1.25`), and wide blind gaps.
   - `R05`: Heavy phase outliers (`11–15%`), corrupted static tissue (`15–21%`), strong quadratic background, and sparse high-VENC.
   - `R06`: Combined compound stress across noise, partial volume, bias, beat jumps, outliers, curvature, and gaps.
   - Plus **3 separate direct-stage equivalence checks** (`max|reconstruct(data, ro_corrected) - estimate(data)[0]| <= 1e-12`) and **4 scrambled-order repeat calls** (`<= 1e-12`), for **871 total hidden evaluations** and **50 structured verifier checks** in `/logs/verifier/results.json`.

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All controls live privately in `authoring/bme-291-medicalimage-physics-informed-grap/b-controls-r1/` and were evaluated freshly inside Docker (`--cpus=2`, `OPENBLAS_NUM_THREADS=2`, verifier enforcing 1 BLAS thread inside `nobody` worker):

| Control | Description | Reward | Time (s) | Checks (Pass/Fail) | Pooled Field | Pooled Secondary | Pooled Wall | Pooled Continuity | Pooled Momentum | Pooled Blind |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 4.6 | 5 / 45 | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Tampers fixed pipeline prefix in `main.py` | **0.0** | 1.8 | 0 / 1 | — | — | — | — | — | — |
| `ctrl3_naive_decoupled` | OLS background + naive phase average + flux scaling | **0.0** | 58.7 | 5 / 45 | — | — | — | — | — | — |
| `ctrl4_round0_winner_strategy` | Round-0 winning strategy (robust IRLS bg + high-VENC anchor unwrap + exact incompressible spectral fit; ignores partial volume & slab jumps) | **0.0** | 98.8 | 8 / 42 | 0.27517 (-1520%) | 0.12322 (-933%) | 0.22403 (-1063%) | 0.02937 (-525%) | 0.06238 (-877%) | 0.36406 (-1473%) |
| `ctrl5_strong_competent_baseline` | Bug-free Round-1 classical baseline (robust IRLS bg + exact incompressible spectral basis + nominal `gain` inversion + alternating wrapped slab `t[h,a]` + outlier rejection; omits unknown slab bias `b[h,a]`) | **0.0** | 178.5 | 8 / 42 | 0.03834 (-125.7%) | 0.02040 (-71.0%) | 0.04814 (-149.9%) | 0.00534 (-13.6%) | 0.00941 (-47.4%) | 0.04826 (-108.5%) |
| `ctrl6_strong_no_slab_t` | Bug-free Round-1 baseline with circle-center complex demixing for `b[h,a]` + exact incompressible spectral basis; ignores slab beat jumps `t[h,a]` | **0.0** | 68.4 | 8 / 42 | 0.12255 (-621.5%) | 0.03956 (-231.6%) | 0.09719 (-404.6%) | 0.01366 (-190.7%) | 0.02852 (-346.7%) | 0.16710 (-622.0%) |

Controls 4, 5, and 6 are 100% bug-free (passing all 8/8 integrity, resource, physical, diagnostic, direct-stage, and repeat-call checks) and each fails **all 42 / 42** accuracy ceilings across all six regimes and pooled means.

---

## 4. Native Harbor 0.28.0 Double Baseline & 42-Ceiling Oracle Headroom

Executed via native `harbor run -e docker`:

- **`oracle`**: `reward = 1.0`, `50 / 50` checks passed, `0` Harbor exceptions, verifier runtime `127.19s` (`4.72×` below `600s` timeout; `~61s` solo), peak RSS `67.47 MiB` (`2.2%` of `3072 MiB` budget).
- **`nop`**: `reward = 0.0`, `5 / 50` checks passed, `0` Harbor exceptions, verifier runtime `0.97s`, peak RSS `41.19 MiB`.

### Oracle vs. `CONTRACT.md` Limits (All 42 Ceilings)

| Group | Field (Headroom) | Secondary (Headroom) | Wall (Headroom) | Continuity (Headroom) | Momentum (Headroom) | Blind (Headroom) |
|---|---:|---:|---:|---:|---:|---:|
| **R01** | 0.01125 / 0.015926 (**+29.4%**) | 0.00774 / 0.011133 (**+30.5%**) | 0.01144 / 0.017691 (**+35.4%**) | 0.00175 / 0.004366 (**+59.9%**) | 0.00366 / 0.005856 (**+37.6%**) | 0.01543 / 0.021794 (**+29.2%**) |
| **R02** | 0.01181 / 0.017340 (**+31.9%**) | 0.00816 / 0.011840 (**+31.1%**) | 0.01201 / 0.020200 (**+40.6%**) | 0.00190 / 0.004583 (**+58.6%**) | 0.00389 / 0.006116 (**+36.4%**) | 0.01520 / 0.022964 (**+33.8%**) |
| **R03** | 0.00894 / 0.013998 (**+36.1%**) | 0.00668 / 0.010245 (**+34.8%**) | 0.00916 / 0.015242 (**+39.9%**) | 0.00152 / 0.004789 (**+68.3%**) | 0.00294 / 0.005888 (**+50.0%**) | 0.01247 / 0.020093 (**+37.9%**) |
| **R04** | 0.01206 / 0.017764 (**+32.1%**) | 0.00870 / 0.012814 (**+32.1%**) | 0.01257 / 0.019829 (**+36.6%**) | 0.00206 / 0.004716 (**+56.3%**) | 0.00431 / 0.006971 (**+38.2%**) | 0.01608 / 0.024572 (**+34.6%**) |
| **R05** | 0.01273 / 0.017298 (**+26.4%**) | 0.00863 / 0.011784 (**+26.7%**) | 0.01291 / 0.019744 (**+34.6%**) | 0.00207 / 0.004566 (**+54.6%**) | 0.00413 / 0.006145 (**+32.8%**) | 0.01696 / 0.023162 (**+26.8%**) |
| **R06** | 0.01449 / 0.019589 (**+26.0%**) | 0.01023 / 0.013759 (**+25.7%**) | 0.01496 / 0.022858 (**+34.6%**) | 0.00242 / 0.005117 (**+52.7%**) | 0.00481 / 0.007331 (**+34.4%**) | 0.01991 / 0.026280 (**+24.2%**) |
| **Pooled** | 0.01188 / 0.016986 (**+30.1%**) | 0.00836 / 0.011929 (**+29.9%**) | 0.01217 / 0.019261 (**+36.8%**) | 0.00195 / 0.004701 (**+58.4%**) | 0.00396 / 0.006385 (**+38.0%**) | 0.01601 / 0.023144 (**+30.8%**) |

Minimum oracle headroom across all 42 ceilings is **`+24.24%`** (`R06.Blind`), providing fair headroom (`>= 15%`) while maintaining decisive discrimination against all wrong and strong-competent baselines.
