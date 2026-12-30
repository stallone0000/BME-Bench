# BME-Bench v1.0 — Role B Blind Independent Grader Report (Round 2)

- **Task ID**: `bme-231-naturecomput-a-computational-appro`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline container, `cpus=2`, `memory_mb=4096`, `gpus=0`)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Strict Blind Independence**: All verifier code (`tests/test.sh`, `tests/worker.py`, `tests/grade.py`) and hidden workload generators were designed, calibrated, written, and frozen strictly from the agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or Role A private files.
2. **Solver-Facing Integrity**: All 7 solver-facing files match the SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte. `environment/column.py[:2660]` ends cleanly at the final statement of `advance` (excluding trailing newline; SHA-256 `ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6`).
3. **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**` — zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs.
4. **Container & Runtime Compliance**: `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64` and keeps the default root user required by Harbor.
5. **Real-BME-Systems Authenticity**: Verified authentic computational neuroscience / systems biology inverse & forward problem grounded in the biophysical cortical mean-field `column.advance` dynamics coupled to a conserved finite receptor-modulator bath (`C, H, T` with irreversible trapping and `+1.15(H+T)` inhibitory decay modulation), conserved synaptic resource depression/recovery (`X, Y, D` with `-0.12(1-X)E` recurrent loss and `X_s(t) E_s(t)` delayed axonal emission), cross-epoch `W` carryover, unregistered 4-site recording bundles (`S_4` within-bundle permutations under nearly-cancelling spatial modes `(1-q^2) B B^T + q^2 I`), time-varying non-invertible partner `leak`, unknown per-site sensitivity `g`, linear `drift`, 5.5% 10x contaminated-Gaussian outliers, missing sweeps, and whole-cortex (`N=68`) delayed tract network replay under sham and repeated focal stimulation. No ambiguities or contradictions were found in `CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | SHA-256 | Role |
|---|---|---|
| `tests/test.sh` | `d2c2862955d2a9100ae1dcfbe9f3f73c22c199185c995c5b596b4d648c34102a` | Entrypoint: sets 2-thread caps (`OPENBLAS/OMP/MKL/TORCH/NUMEXPR/VECLIB`), restricts `/tests` (`chmod 700`), registers `trap cleanup EXIT`, runs `grade.py`, guarantees `/logs/verifier/{results.json,reward.txt}`. |
| `tests/worker.py` | `3575021b85ffb079eb1be83a1451e1a00cc993207b9e43ac22d67b98b615673` | Runs inside an isolated unprivileged `nobody` subprocess containing ONLY copies of `/workspace/column.py` and `/workspace/network.py`. Imports `column`, wraps `column.advance` (call counters + optional `+0.08` Hz shift), imports `network`, enforces read-only input arrays and `theta` (via `flags.writeable=False` + SHA-256 post-call checks), checks wrapper identity, validates plain `float64` finite `np.ndarray` returns, reports peak RSS & timings. |
| `tests/grade.py` | `6761b644d840fb0f0b87890a7238862c0b00ac1d6609e2485eb9746161ba17ad` | Self-contained independent reference dynamics, synthetic hemispheric 68-region cortical connectome, and deterministic workload generators for all 9 hidden families (49 mandatory checks). |

### Nine Hidden Verification Families (49 Mandatory Checks)

1. **`submission_integrity` (5 checks)**: regular non-symlink files, `[1, 524288]` B size bounds, exact 2660-byte immutable `column.py` prefix SHA-256, main worker clean execution (`<= 540s`, empty stdout, wrapper intact, inputs & `theta` unmodified), combined peak RSS (`worker + parent < 3072 MiB`).
2. **`operator_coupling_probe` (8 checks)**: unscored `B=4, N=8, R=3, M=7, K=3, L=19` workload (`60s` per run) comparing unshifted (`0.0` Hz) vs shifted (`+0.08` Hz) wrapped `column.advance`. Verifies call counts (`>=1` in `identify`, `>=L` in `replay`), bounds/nonnegativity, exact unshifted & shifted forward reconstruction (`<= 2e-7*(1+|ref|)`), `max|theta_s - theta_0| > 0.005`, `max|out_s - ref_unshifted(theta_s)| > 0.001`, and reference pool conservation (`<= 1e-12`).
3. **`boundary_determinism_probe` (7 checks)**: unscored `B=4, N=8, R=3, M=7, K=3, L=19` adversarial edge-case workload (`90s` per run) executed twice in fresh unprivileged processes. Includes zero dose `[0,0,0]`, full last-epoch bolus `[0,0,1]`, full first-epoch bolus `[1,0,0]`, weak & strong drift (`0.05..3.5`), negative rectified drives, disconnected regions, short (`lag=1`) and super-long (`lag > L`, up to `31`) delays, non-invertible `0.5/0.5` and full-swap `1.0/0.0` leak, full-epoch and full-detector NaN sweeps, and identical-arm subjects (`sham == probe`). Verifies cross-process determinism (`<= 1e-12`), identical-arm symmetry (`<= 1e-12`), call counts, bounds/nonnegativity, exact reconstruction (`<= 2e-7`), and conservation (`<= 1e-12`).
4. **`main_forward_physics_and_conservation` (4 checks)**: full `B=512 (4x128), N=68, R=3, M=16, K=9, L=120` cohort verifying call counts (`>=1`, `>=120`), bounds (`mean ± spread ± 1e-12`), nonnegativity (`out >= 0`), componentwise reconstruction across all 25,067,520 outputs (`<= 2e-7*(1+|ref|)`), and pool conservation (`X+Y+D=1`, `C+mean(H+T)=cum_dose`, `T` monotone non-decreasing, nonnegativity to `1e-12`).
5. **`regime_0_rest` (5 checks)**: subjects `0..127` against all 5 inclusive `CONTRACT.md` ceilings.
6. **`regime_1_elevated_adaptation` (5 checks)**: subjects `128..255` against all 5 inclusive `CONTRACT.md` ceilings.
7. **`regime_2_prolonged_inhibition` (5 checks)**: subjects `256..383` against all 5 inclusive `CONTRACT.md` ceilings.
8. **`regime_3_fast_excitation` (5 checks)**: subjects `384..511` against all 5 inclusive `CONTRACT.md` ceilings.
9. **`pooled_cohort_sla` (5 checks)**: unweighted mean of the 4 regime losses against all 5 pooled `CONTRACT.md` ceilings.

---

## 3. Native Harbor 0.28.0 Double Baseline Results

| Agent | Reward | Passed / Total | Exceptions | Grader Wall Time | Timeout Ratio (`600s / T`) | Combined Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | **49 / 49** | **0** | **118.489 s** (`main_worker=107.47s`, `identify=101.99s`, `replay=4.87s`) | **5.06x** (`>= 4x`) | **1261.05 MiB** (`687.76 + 573.29 < 3072`) |
| **`nop`** | **0.0** | **4 / 49** | **0** | **5.520 s** | — | **800.81 MiB** |

- Oracle physics verification precision: operator probe reconstruction `1.19e-14` (unshifted) / `1.10e-14` (shifted), `max|dtheta|=9.308 > 0.005`, `max|dout_shift|=1.800 > 0.001`; boundary determinism `0.00e+00`, identical-arm diff `0.00e+00`, reconstruction `9.24e-15`; main cohort reconstruction `1.11e-11`, pool conservation `3.44e-15`.

### Oracle Loss vs. All 25 `CONTRACT.md` Ceilings (Minimum Headroom: `+15.37%`)

| Regime | Decay (Loss / Ceil / HR) | Adaptation (Loss / Ceil / HR) | Tonic (Loss / Ceil / HR) | Population (Loss / Ceil / HR) | Evoked (Loss / Ceil / HR) |
|---|---:|---:|---:|---:|---:|
| **Rest** | `0.2691 / 0.393 (+31.5%)` | `0.3198 / 0.436 (+26.7%)` | `0.2657 / 0.388 (+31.5%)` | `0.6398 / 0.756 (+15.4%)` | `0.7906 / 1.187 (+33.4%)` |
| **Elevated adaptation** | `0.2777 / 0.375 (+26.0%)` | `0.3410 / 0.489 (+30.3%)` | `0.2698 / 0.369 (+26.9%)` | `0.3187 / 0.425 (+25.0%)` | `0.4526 / 0.600 (+24.6%)` |
| **Prolonged inhibition** | `0.2927 / 0.425 (+31.1%)` | `0.4092 / 0.538 (+23.9%)` | `0.3264 / 0.440 (+25.8%)` | `0.5426 / 0.723 (+25.0%)` | `0.7284 / 0.990 (+26.4%)` |
| **Fast excitation** | `0.2720 / 0.391 (+30.4%)` | `0.3380 / 0.449 (+24.7%)` | `0.2976 / 0.402 (+26.0%)` | `0.4628 / 0.668 (+30.7%)` | `0.7252 / 1.115 (+35.0%)` |
| **Pooled** | `0.2779 / 0.389 (+28.6%)` | `0.3520 / 0.470 (+25.1%)` | `0.2899 / 0.393 (+26.2%)` | `0.4910 / 0.632 (+22.3%)` | `0.6742 / 0.956 (+29.5%)` |

---

## 4. Independent Wrong-Control Discrimination Matrix (7 Controls — All `0.0`)

All controls were stored privately in `authoring/bme-231-naturecomput-a-computational-appro/b-controls/r2/` and evaluated against the frozen `tests/test.sh` inside `--cpus=2 --memory=4096m --network none` containers (with the temporary verify image `bmebench-b-bme-231-naturecomput-a-computational-appro:verify` deleted afterward).

| # | Control | Description | Reward | Pass / Total | Pooled `[Dec, Ada, Ton, Pop, Evk]` (Ceil: `[0.389, 0.470, 0.393, 0.632, 0.956]`) | Failing Families / Mechanism Caught |
|---|---|---|---:|---:|---|---|
| 1 | `nop` (Harbor) | Untouched starter workspace | **0.0** | `4 / 49` | N/A (`NotImplementedError`) | Fails 8/9 families (45 cases) |
| 2 | `archived_r1_winner` | Archived Round-1 winning strategy (`a-controls/r1_winner`) | **0.0** | `20 / 49` | `[2.085, 2.364, 2.055, 2.969, 2.639]` | Fails forward reconstruction in all 3 workloads + **25/25** SLA ceilings across all 5 SLA families |
| 3 | `standalone_bypass` | Full optimal solver bypassing `column.advance` via local copy | **0.0** | `43 / 49` | `[0.327, 0.396, 0.333, 0.536, 0.719]` (passes 25/25 SLAs) | Caught by anti-bypass call counts (`0` calls) + shifted reconstruction + `identify` & `replay` operator-shift probes across 3 families (6 cases) |
| 4 | `decoupled_no_ligand_bath` | Exact `replay` + `column.advance` + drift + outliers + annealed $S_4$ EM + spatial shrinkage, omitting finite ligand bath (`C,H,T`) in `identify` | **0.0** | `24 / 49` | `[1.723, 2.139, 1.675, 2.282, 2.202]` | Passes all 24 structural/probe/physics checks; fails **25/25** SLA ceilings across all 5 SLA families |
| 5 | `strong_baseline_no_spatial_shrink` | Full bug-free solver (`column.advance`, exact replay, bath, depression, drift, exact 5.5%/10x outlier mixture, annealed $S_4$ permutation alignment), omitting spatial prior shrinkage `(1-q^2) B B^T + q^2 I` | **0.0** | `29 / 49` | `[0.521, 0.592, 0.529, 0.731, 0.899]` | Passes all 24 structural/probe/physics checks; fails **20/25** SLA ceilings across all 5 SLA families |
| 6 | `strong_baseline_l2_outliers` | Full bug-free solver (bath, depression, drift, annealed $S_4$ EM, full spatial shrinkage), using standard L2 loss instead of 5.5%/10x outlier mixture | **0.0** | `27 / 49` | `[0.507, 0.613, 0.535, 0.802, 0.952]` | Passes all 24 structural/probe/physics checks; fails **22/25** SLA ceilings across all 5 SLA families |
| 7 | `strong_baseline_bundle_mean_perm` | Full bug-free solver (bath, depression, drift, exact outlier mixture, full spatial shrinkage), using single-start bundle-mean EM initialization instead of multi-start annealed $S_4$ EM | **0.0** | `44 / 49` | `[0.378, 0.442, 0.384, 0.595, 0.766]` | Passes all 24 structural/probe/physics checks; fails **5/25** SLA ceilings across **2 distinct regime families** (`regime_0_rest` 4/5, `regime_1_elevated_adaptation` 1/5) |

Note: Control 3 (`standalone_bypass`) simultaneously provides an independent blind solver verification of the SLA feasibility — our own independently written solver passed all 25/25 accuracy ceilings (`Pooled: 0.327, 0.396, 0.333, 0.536, 0.719`) while being rejected solely for bypassing `column.advance`.

---

## 5. Hygiene & Readiness Sign-Off

- Temporary image `bmebench-b-bme-231-naturecomput-a-computational-appro:verify` removed; zero running/orphaned containers remain.
- `tasks/bme-231-naturecomput-a-computational-appro/tests/` contains only `test.sh`, `worker.py`, and `grade.py` (zero private controls or scratch artifacts).
- Ready for Role C review (`B-STATUS.json` set to `"ready_for_c"`).
