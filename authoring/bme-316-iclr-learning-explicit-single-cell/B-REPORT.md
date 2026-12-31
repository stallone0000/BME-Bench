# Role B Blind Independent Verification Report — `bme-316-iclr-learning-explicit-single-cell`

## 1. Blind Pre-Check & Authenticity Audit

- **Strict blind independence**: The entire hidden verifier (`tests/test.sh`, `tests/verifier.py`, `tests/worker.py`) was designed, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/smoke.py`, `environment/lib/model.py`, `environment/lib/mmd.py`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or any Role A authoring artifacts.
- **Day-1 anonymity & provenance audit**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, mirror URLs, symlinks, or archives appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Base image & container user**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and retains the default root user required by Harbor 0.28.0.
- **Real-BME-systems authenticity**: The task requires reconstructing non-stationary continuous-time single-cell differentiation generators $A(s) \in \mathbb{R}^{5 \times 5}$ (`dz/dt = A(s) z`) from destructive, unpaired multi-visit single-cell snapshots (`(N=192, T=5, M=32, 5)`) with visit-local plate offsets, heavy-tailed cell outliers, whole-aliquot displacements (including at entry), maturity-correlated entry states, and a dominant coordinated commitment transition superimposed on slower drift. Scoring executes strictly through the real upstream `Dynamics.decode_trajectory`, `Dynamics.contributions`, and `MMDLoss` classes.
- **Contract clarity**: `CONTRACT.md` specifies exact tensor shapes, dtypes, conserved-PC0 invariant, Frobenius norm cap ($\le 2$), exact metric formulas (W1 optimal assignment at $t=0.62$, Laplace $\mathrm{MMD}^2$ at $t=1.76$, transition velocity RMS on the 4 queries nearest the commitment midpoint at $t=1.18$, and signed off-diagonal excess/missing gene-space contributions at $t=0$), and inclusive pooled and per-regime limits with zero ambiguity or undocumented tie-breaks.

---

## 2. Independent Verifier Architecture (`tasks/bme-316-iclr-learning-explicit-single-cell/tests/`)

- **Harbor 0.28.0 main-container execution**: Pure `tests/test.sh` + `tests/verifier.py` + `tests/worker.py` (no `tests/Dockerfile`), `trap cleanup EXIT`, offline deterministic execution (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), writing `/logs/verifier/results.json` and binary `/logs/verifier/reward.txt`.
- **Process isolation & anti-bypass**:
  - `verifier.py` verifies exact SHA-256 digests of `CONTRACT.md`, `LICENSE`, `smoke.py`, `lib/__init__.py`, `lib/mmd.py`, and the `lib/model.py` header through `# Editable encoder below`.
  - The parent verifier executes ONLY the SHA-256-verified `Dynamics` prefix and `lib/mmd.py` for scoring — never executing untrusted candidate code in the scoring process.
  - Candidate code runs in one persistent isolated worker (`worker.py`) over a dedicated binary pipe FD (redirecting `stdout` to `stderr` so diagnostic prints cannot corrupt IPC), constructing a fresh `Encoder()` per panel and verifying `issubclass(Encoder, Dynamics)`.
- **15 Hidden Test Families (`34` graded cases covering `388` fresh hidden panel evaluations)**:
  1. `F00_integrity_and_contract` (3 cases): SHA-256 integrity of supplied files, `lib/model.py` header integrity, and `Encoder(Dynamics)` inheritance/interface check.
  2. `F01_invariants_determinism_and_edges` (4 cases): fresh-instance determinism ($\le 10^{-10}$), single-plate/5-plate + boundary/duplicate query invariants (`-1.0`, `1.0`, duplicate `0.0`), reversed-query order consistency ($\le 10^{-9}$), and permuted well-order consistency ($\le 0.08$ mean Frobenius diff).
  3. `R01_baseline_balanced` .. `R12_compound_stress` (12 distinct adversarial biological/technical regimes × 32 independent panels = 384 panels; 2 cases per regime: 32-panel schema/physical invariant gate + 5-metric regime SLA gate):
     - `R01_baseline_balanced`: balanced maturity sampling, moderate transition sharpness, 3–4 plates/visit.
     - `R02_sharp_commitment`: steep commitment transition ($k \in [8.5, 13.0]$).
     - `R03_offcenter_transition`: off-center commitment midpoint ($|s_c| \in [0.35, 0.56]$).
     - `R04_boundary_extrapolation`: observed wells restricted to $[-0.84, 0.84]$, queries extrapolated to $[-1, 1]$.
     - `R05_uneven_sparse_gap`: clustered maturity sampling with sparse region around $s_c$.
     - `R06_strong_plate_shifts`: 4–5 plates/visit with large additive shifts ($\sigma=0.95$) and plate-maturity assignment bias.
     - `R07_heavy_cell_outliers`: 11% heavy-tailed individual cell outliers ($\sigma=4.2$).
     - `R08_aliquot_displacements`: elevated whole-aliquot displacements ($\sigma=1.5$) including at entry $t=0$.
     - `R09_noncontractive_rotational`: non-symmetric rotational and mildly expanding operators $A(s)$.
     - `R10_irregular_visits`: irregular visit schedules across $[0, 2]$ days.
     - `R11_maturity_correlated_entry`: strong correlation ($\rho=0.80$) between entry well means and maturity + biased plate assignment.
     - `R12_compound_stress`: combined sharp transition + uneven sampling + irregular visits + 4–5 biased plates + cell outliers + aliquot displacements + non-contractive dynamics + boundary extrapolation.
  4. `F14_pooled_and_resource_gates` (3 cases): 5-metric pooled SLA check across all 12 regimes, combined peak RSS (`VmHWM` parent + worker $\le 3072\text{ MiB}$), and total wall-clock budget ($\le 600\text{ s}$).

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Commands executed verbatim with `harbor run -e docker` (0 Harbor exceptions on both runs):

| Run | Reward | Cases Passed | Verify Time | Timeout Budget | Peak Memory (Parent + Worker) |
|---|---:|---:|---:|---:|---:|
| Harbor `oracle` | **1.0** | **34 / 34** | **51.94 s** (`11.55×` margin) | 600.0 s | 1046.9 MiB (`552.1 + 494.8`) |
| Harbor `nop` | **0.0** | **21 / 34** (13 fail) | **17.36 s** | 600.0 s | 1042.5 MiB (`552.8 + 489.6`) |

### Oracle vs. Contract Limits (Pooled & Worst Regime)

Every continuous SLA axis sits cleanly inside the `15%–24%` fair oracle headroom sweet spot:

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Worst-Regime Headroom | Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| `early_transport` | `0.021261` | `0.025400` | **+16.3%** | `0.022447` | `0.029050` | **+22.7%** | `R04_boundary_extrapolation` |
| `late_discrepancy` | `0.002494` | `0.003130` | **+20.3%** | `0.002896` | `0.003540` | **+18.2%** | `R09_noncontractive_rotational` |
| `transition_velocity` | `0.013717` | `0.017550` | **+21.8%** | `0.016649` | `0.021700` | **+23.3%** | `R12_compound_stress` |
| `excess_contribution` | `0.001009` | `0.001215` | **+16.9%** | `0.001078` | `0.001405` | **+23.3%** | `R04_boundary_extrapolation` |
| `missing_contribution` | `0.000946` | `0.001170` | **+19.1%** | `0.001058` | `0.001350` | **+21.7%** | `R04_boundary_extrapolation` |

### Per-Regime Oracle Breakdown (32 Panels Each)

| Regime | Early transport | Late discrepancy | Transition velocity | Excess contribution | Missing contribution |
|---|---:|---:|---:|---:|---:|
| `R01_baseline_balanced` | 0.021996 | 0.002539 | 0.014237 | 0.001057 | 0.000969 |
| `R02_sharp_commitment` | 0.020979 | 0.002469 | 0.015983 | 0.000999 | 0.000970 |
| `R03_offcenter_transition` | 0.019938 | 0.002216 | 0.012992 | 0.001003 | 0.000908 |
| `R04_boundary_extrapolation` | 0.022447 | 0.002682 | 0.011298 | 0.001078 | 0.001058 |
| `R05_uneven_sparse_gap` | 0.021161 | 0.002446 | 0.013636 | 0.001074 | 0.000939 |
| `R06_strong_plate_shifts` | 0.020891 | 0.002398 | 0.012676 | 0.000966 | 0.000924 |
| `R07_heavy_cell_outliers` | 0.020811 | 0.002320 | 0.012700 | 0.001019 | 0.000963 |
| `R08_aliquot_displacements` | 0.020243 | 0.002267 | 0.012320 | 0.000933 | 0.000964 |
| `R09_noncontractive_rotational` | 0.022103 | 0.002896 | 0.015930 | 0.000929 | 0.000896 |
| `R10_irregular_visits` | 0.020850 | 0.002369 | 0.011272 | 0.001008 | 0.000909 |
| `R11_maturity_correlated_entry` | 0.021819 | 0.002470 | 0.014906 | 0.001033 | 0.000975 |
| `R12_compound_stress` | 0.021894 | 0.002854 | 0.016649 | 0.001009 | 0.000881 |

---

## 4. Independent Wrong-Control Discrimination Matrix

All 6 independent wrong controls (kept privately in `b-controls/`) were evaluated against the frozen verifier and scored `0.0`:

| Control | Description | Reward | Pass / Total | Verify Time | Pooled Early Transport (lim `0.0254`) | Pooled Late Disc. (lim `0.00313`) | Pooled Trans. Vel. (lim `0.01755`) | Pooled Excess (lim `0.001215`) | Pooled Missing (lim `0.00117`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `nop` (Harbor) | Untouched starter returning zeros | **0.0** | 21 / 34 | 17.4 s | `0.382529` (-1406%) | `0.154412` (-4833%) | `0.218999` (-1148%) | `0.000000` (+100%) | `0.023760` (-1931%) |
| 2. `ctrl2_standalone_bypass` | Breaks `Dynamics` inheritance (anti-bypass control) | **0.0** | 4 / 6 | 2.4 s | aborted at `F00` | aborted at `F00` | aborted at `F00` | aborted at `F00` | aborted at `F00` |
| 3. `ctrl3_decoupled_static` | Naive per-plate median subtraction + single global static finite-difference `A` | **0.0** | 21 / 34 | 17.9 s | `0.241064` (-849%) | `0.090068` (-2778%) | `0.111501` (-535%) | `0.006904` (-468%) | `0.013024` (-1013%) |
| 4. `ctrl4_strong_competent_poly` | Strong baseline A: Huber cell M-estimator + latent `u_n` EIV + joint plates + aliquot Tukey IRLS + exact `expm`, Chebyshev degree-3 polynomial `A(s)` | **0.0** | 21 / 34 | 358.7 s | `0.072202` (-184%) | `0.014556` (-365%) | `0.047373` (-170%) | `0.002900` (-139%) | `0.004431` (-279%) |
| 5. `ctrl5_strong_competent_tanh_no_eiv` | Strong baseline B: Huber cell means + joint plates + exact `tanh` commitment transition + exact `expm`, using observed `m[:, 0]` directly (no latent EIV or aliquot IRLS) | **0.0** | 21 / 34 | 182.5 s | `0.090867` (-258%) | `0.019532` (-524%) | `0.052326` (-198%) | `0.004901` (-303%) | `0.003341` (-186%) |
| 6. `ctrl6_strong_competent_rbf_eiv` | Strong baseline C: Huber cell M-estimator + latent `u_n` EIV + joint plates + aliquot Tukey IRLS + exact `expm` + 6-node Gaussian RBF + linear drift basis | **0.0** | 21 / 34 | 287.5 s | `0.047737` (-88%) | `0.007416` (-137%) | `0.036560` (-108%) | `0.001781` (-47%) | `0.002851` (-144%) |

All three strong competent baselines (`ctrl4`, `ctrl5`, `ctrl6`) completed all 384 panels well inside the 600 s timeout and 3 GiB memory budget, passed all 21 structural/invariant/edge/resource checks, and cleanly failed all 12 regime SLAs and all 5 pooled continuous axes.

---

## 5. Verdict

`ready_for_c` — Independent blind verifier verified on Harbor 0.28.0 (`oracle = 1.0`, `nop = 0.0`, 0 exceptions), fair `16.3%–23.3%` oracle headroom across all pooled and worst-regime continuous axes, `11.55×` runtime budget margin, and 6/6 independent wrong controls (including three strong competent baselines) decisively rejected at `0.0`.
