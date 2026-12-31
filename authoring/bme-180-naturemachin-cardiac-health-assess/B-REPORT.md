# Role B Independent Blind Verification Report — `bme-180-naturemachin-cardiac-health-assess` (Round 2)

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

1. **Blind Independence**: Read only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to designing, implementing, and validating the hidden verifier (`tests/test.sh`, `tests/grade.py`, `tests/sim.py`, `tests/worker.py`). All 9 public SHA-256 digests matched `PUBLIC-HANDOFF.md` exactly.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, or internal mirror paths in `instruction.md`, `task.toml`, `environment/**`, `receiver.npy` (verified flat `<f4` array of 56,149 values with clean 128-byte NumPy header), or `tests/**`.
3. **Container & Runtime Setup**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets single-threaded BLAS/OpenMP variables.
4. **Real-BME-Systems Authenticity**: Verified authentic biomedical streaming multi-modal inverse problem built directly on the upstream multi-channel patch Transformer receiver (`network/backbone.py` + frozen `network/receiver.npy` + `ChannelWiseLinear` readout in `network/model.py`). Requires causal beat-by-beat 12-lead ECG reconstruction from 2 rotated/mixed wearable ECG leads + PPG across unannounced strap reorientation/gain jumps, conduction switching, lagged exertion/recovery, piecewise-linear clock warps, coupled repolarization/vascular transient episodes, single-channel post-mixing contact offsets, localized motion transients, random packet erasures, 4 two-beat total electrical outages, and exact Einthoven/Goldberger physical limb identities.
5. **Contract Consistency**: `CONTRACT.md` has zero ambiguity, contradiction, or undocumented tie-breaks. All 66 numerical limits, acquisition distributions, stochastic laws, and interface/causality rules are fully specified.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-180-naturemachin-cardiac-health-assess/tests/`)

- **`tests/sim.py`**: Independently constructed 3D cardiac dipole loop + subject-specific lead-field projection (obeying exact Einthoven & Goldberger identities) + PPG systolic/reflection waveform generator, paired with a deterministic 4 × 3 × 3 × 32 = 1,152-recording (36,864-beat) population simulator (`master_seed=2026123101`) implementing all `CONTRACT.md` equations, arbitrary `ids` channel-order permutations (all 6 permutations of `(e_lo, e_hi, 12)`), ascending-ID electrical mixing, contact offsets, additive artifacts, packet erasures, 2-beat electrical outage bursts, and float64 metric computation.
- **`tests/worker.py`**: Isolated Python worker subprocess (`python3 -I`, `/workspace` prepended to `sys.path`). Duplicates `fd 1` for fixed-size binary frame I/O and redirects `fd 1` / `sys.stdout` to an anonymous temp file before importing candidate modules so any candidate stdout write is cleanly caught without corrupting the protocol. Enforces strict `DenseHead` instantiation + `load_state_dict(..., strict=True)` per recording, `eval()` + `torch.no_grad()`, CPU/dtype/shape/finiteness checks, and bit-for-bit input non-mutation checks on every beat. Raw wearable waveforms, targets, and latent variables never leave the grader process.
- **`tests/grade.py`** & **`tests/test.sh`**: Runs 9 mandatory verification families totaling **81 hidden checks** under single-threaded CPU execution (`<= 1170 s`, parent + worker peak RSS `<= 3072 MiB`), writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 81/81 pass, else `0.0`).

### Hidden Verification Families (9 Families, 81 Mandatory Checks)
1. **`integrity_and_immutability` (5 checks)**: Exact SHA-256 verification of `network/__init__.py`, `network/backbone.py`, `network/receiver.npy`; exact byte-for-byte SHA-256 verification of the first 35 lines of `network/model.py`; `DenseHead` subclass and `strict=True` state loading.
2. **`interface_and_zero_calibration` (1 check)**: Zero-calibration tensor interface check across 3 distinct `ids` permutations (`[1,7,12]`, `[12,7,0]`, `[10,12,7]`) plus input non-mutation.
3. **`causality_determinism_and_interventions` (4 checks)**: Bit-for-bit prefix replay across all 4 lead pairs; cross-recording state isolation after running a full 32-beat distractor recording; zero-tokens intervention sensitivity (finite & differing); zero-readout (`weight=0, bias=0`) intervention sensitivity proving genuine dependence on `ChannelWiseLinear` (`wearable`).
4. **`physical_invariants_and_bounds` (2 checks)**: Across all 36,864 committed normal beats, `max(|X|) <= 4.0 mV` and Einthoven/Goldberger limb identities (`III`, `aVR`, `aVL`, `aVF` from `I`, `II`) within `<= 1e-5 mV` at every sample.
5. **`lead_pair_regimes` (24 checks)**: 4 lead pairs (`I + V2`, `II + V2`, `I + II`, `V2 + V5`, 288 subjects each, permuted `ids`) × 6 axes.
6. **`contact_condition_regimes` (18 checks)**: 3 contact stress regimes (`Rotation`, `Motion`, `Loss`, 384 subjects each) × 6 axes.
7. **`activity_schedule_regimes` (18 checks)**: 3 non-stationary activity regimes (`Gradual`, `Moderate`, `Brisk`, 384 subjects each) × 6 axes.
8. **`pooled_overall_slas` (6 checks)**: Unweighted pooled mean across all 1,152 recordings (36,864 beats) × 6 axes (float64 inclusive ceilings without rounding).
9. **`resource_and_runtime_budget` (3 checks)**: Total peak RSS (grader + worker) `<= 3072 MiB`, total runtime `<= 1170 s`, zero stdout pollution.

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

| Baseline | Reward | Checks Passed | Exceptions | Verify Time (s) | Peak RSS Sum (MiB) | Timeout Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Harbor `oracle` | **1.0** | **81 / 81** | 0 | **162.97 s** (178 s total Harbor job) | **1238.91 MiB** | **7.36×** (`1200 / 162.97`) |
| Harbor `nop` | **0.0** | 5 / 6 (aborted on `NotImplementedError`) | 0 | **1.50 s** (17 s total Harbor job) | 1029.82 MiB | — |

### Oracle Performance vs. Contract Ceilings (All 66 Continuous SLAs — 0 Cells Below 15% Headroom)

| Subset | Wave (µV / margin) | Excursion (µV / margin) | ActiveST (µV / margin) | QuietST (µV / margin) | Late (µV / margin) | Outage (µV / margin) |
|---|---:|---:|---:|---:|---:|---:|
| I + V2 | 13.29 / 18.28 (+27.3%) | 22.94 / 35.57 (+35.5%) | 31.02 / 43.70 (+29.0%) | 19.96 / 24.75 (+19.3%) | 16.86 / 21.93 (+23.1%) | 21.23 / 29.45 (+27.9%) |
| II + V2 | 11.66 / 16.77 (+30.5%) | 21.61 / 35.19 (+38.6%) | 27.19 / 38.93 (+30.1%) | 18.66 / 22.12 (+15.6%) | 14.51 / 19.29 (+24.8%) | 19.48 / 28.23 (+31.0%) |
| I + II | 12.38 / 18.15 (+31.8%) | 21.41 / 36.66 (+41.6%) | 28.25 / 41.55 (+32.0%) | 19.19 / 25.87 (+25.8%) | 16.45 / 21.16 (+22.3%) | 19.71 / 28.76 (+31.5%) |
| V2 + V5 | 12.33 / 17.08 (+27.8%) | 21.99 / 36.02 (+38.9%) | 28.50 / 40.24 (+29.2%) | 19.12 / 22.93 (+16.6%) | 15.19 / 19.92 (+23.8%) | 19.79 / 27.84 (+28.9%) |
| Rotation | 12.11 / 17.10 (+29.2%) | 21.59 / 35.27 (+38.8%) | 28.11 / 40.63 (+30.8%) | 19.06 / 23.71 (+19.6%) | 15.37 / 19.95 (+22.9%) | 20.02 / 28.24 (+29.1%) |
| Motion | 12.65 / 17.86 (+29.2%) | 22.30 / 36.31 (+38.6%) | 29.37 / 41.38 (+29.0%) | 19.25 / 24.40 (+21.1%) | 16.13 / 20.93 (+23.0%) | 20.34 / 29.04 (+29.9%) |
| Loss | 12.49 / 17.76 (+29.7%) | 22.07 / 36.00 (+38.7%) | 28.75 / 41.80 (+31.2%) | 19.40 / 23.63 (+17.9%) | 15.76 / 21.06 (+25.2%) | 19.80 / 28.87 (+31.4%) |
| Gradual | 12.07 / 17.04 (+29.2%) | 21.79 / 35.67 (+38.9%) | 28.56 / 41.16 (+30.6%) | 18.98 / 24.45 (+22.4%) | 15.47 / 20.07 (+22.9%) | 18.86 / 27.05 (+30.3%) |
| Moderate | 12.47 / 17.55 (+29.0%) | 22.24 / 35.71 (+37.7%) | 28.94 / 40.71 (+28.9%) | 19.19 / 23.89 (+19.7%) | 15.76 / 20.62 (+23.6%) | 20.13 / 28.62 (+29.7%) |
| Brisk | 12.70 / 18.12 (+29.9%) | 21.94 / 36.20 (+39.4%) | 28.73 / 40.75 (+29.5%) | 19.53 / 24.05 (+18.8%) | 16.02 / 21.25 (+24.6%) | 21.18 / 30.49 (+30.5%) |
| **Pooled** | **12.41 / 17.57 (+29.3%)** | **21.99 / 35.86 (+38.7%)** | **28.74 / 41.27 (+30.4%)** | **19.23 / 23.92 (+19.6%)** | **15.75 / 20.65 (+23.7%)** | **20.05 / 28.72 (+30.2%)** |

- Minimum oracle headroom across all 66 continuous SLAs: **`+15.62%`** (`II + V2:QuietST`), binding pooled axes at **`+19.6%`** (`QuietST`) and **`+23.7%`** (`Late`).

## 4. Independent Wrong-Control Discrimination Matrix (5 Controls — All Failed `0.0`)

Private control scripts and outputs are stored in `authoring/bme-180-naturemachin-cardiac-health-assess/b-controls-r2/` (none inside `tasks/`).

| Control | Description | Reward | Pass / Fail | Pooled Wave | Pooled Exc | Pooled ActiveST | Pooled QuietST | Pooled Late | Pooled Outage | Primary Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. `nop` (Harbor) | Untouched starter workspace | **0.0** | 5 / 1 | — | — | — | — | — | — | Raises `NotImplementedError` |
| 2. `standalone-bypass` | Ignores `wearable` readout, uses raw token perturbation on `cal[0,4]` | **0.0** | 14 / 67 | 72.28 | 125.28 | 120.20 | 43.95 | 92.66 | 72.23 | Fails `intervention_zero_readout_projection_dependence` (`max_diff=0.0`) + all 66 SLAs |
| 3. `decoupled_static` | Uses `wearable`, static per-beat `(p, k)` fit without warps/rotation/transients/PPG | **0.0** | 15 / 66 | 53.23 | 74.43 | 111.82 | 31.76 | 54.52 | 53.98 | Fails all 66 SLAs (all 4 regime families) |
| 4. `strong_competent` | Bug-free causal tracker (`ids` unscramble, Huber `(p,e,h,D,S,Q,P,G,theta,A)`, jump reset, AR(1) + PPG outage update, ridge `(a,d,w)`, limb identities; lacks coupled ECG+PPG episode HMM & contact-offset disentanglement) | **0.0** | 15 / 66 | 31.37 | 52.02 | 72.65 | 54.38 | 43.94 | 34.29 | Fails all 66 SLAs across all 6 axes (all 4 regime families) |
| 5. `r1_winner` (archived Round-1 winner) | Archived Round-1 passing strategy (`a-controls/r1_winner/network/`) | **0.0** | 26 / 55 | 26.61 | 38.90 | 113.61 | 19.74 | 38.09 | 31.52 | Passes `QuietST` only (11/66 SLAs); fails 55/66 SLAs across `Wave`, `Excursion`, `ActiveST`, `Late`, `Outage` in all 4 regime families |
| *Contract Ceilings (Pooled)* | *Inclusive upper bounds* | — | — | *17.57* | *35.86* | *41.27* | *23.92* | *20.65* | *28.72* | — |
| *Oracle (Harbor)* | *Reference solution* | **1.0** | **81 / 0** | **12.41** | **21.99** | **28.74** | **19.23** | **15.75** | **20.05** | Passes all 81 checks |

## 5. Verdict

`ready_for_c`. The hidden verifier is completely independent, deterministic, leak-free, executes in 163 s (`7.36×` below the 1200 s verifier timeout) and 1239 MiB total peak RSS (`< 3072 MiB`), confirms `oracle = 1.0` with `>= 15.62%` fair headroom on all 66 continuous SLAs, confirms `nop = 0.0`, and cleanly rejects all 5 wrong controls (including a full bug-free classical baseline and the archived Round-1 winning strategy).
