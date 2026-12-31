# Role B Blind Independent Grader Report — `bme-180-naturemachin-cardiac-health-assess` (Round 1)

## 1. Blind Pre-Check, Authenticity & Round 1 Repair Summary

- **Blind Design & Contract Fidelity**: The Round 1 hidden verifier (`tasks/bme-180-naturemachin-cardiac-health-assess/tests/{test.sh,verify.py,worker.py,generator.py}`) was independently authored strictly from `environment/CONTRACT.md`, `instruction.md`, `task.toml`, and `PUBLIC-HANDOFF.md`.
- **Day-1 Anonymity & Integrity**: All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. Zero matches for paper titles, authors, venues, DOIs, arXiv IDs, GitHub/GitLab URLs, model acronyms, local usernames, hostnames, internal paths, or mirror URLs across `tasks/bme-180-naturemachin-cardiac-health-assess/`. `network/receiver.npy` is a flat 56,149-element `<f4` array with zero embedded metadata.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps the default root user, sets single-threaded BLAS/OMP/MKL/PyTorch defaults, and requires zero network access (`allow_internet = false`).
- **Real-BME-Systems Authenticity**: Authentic 250 Hz wearable dual-ECG + optical PPG patch-transformer receiver (`Encoder`, `Transformer`, `Attention`, `FeedForward`, `ChannelWiseLinear` with frozen `receiver.npy` weights) and beat-causal 12-lead inverse ECG reconstruction coupling 3D cardiac dipole lead geometry, exact Einthoven/Goldberger limb-potential conservation (`<= 1e-5 mV`), effort-lagged repolarization hysteresis (`h_n = 0.8 h_{n-1} + 0.2 e_n`), piecewise beat-clock warps (`D, S, Q, P`), unannounced strap rotation & shared gain switches, and four two-beat total electrical outages requiring PPG-guided state continuity.
- **Round 1 Repair Changes (Addressing Role C Audit)**:
  1. **Balanced frontal VCG dipole loop in `tests/generator.py`**: Opened the previously near-collinear frontal `(I, II)` QRS loop (`q_vec`, `s_vec`, `d2_vec`) and gently balanced the frontal-vs-anterior `t_vec`/`t_pat_shift`/`st_vec` orientation while remaining 100% faithful to `CONTRACT.md`, lifting `sla:I + II:T` oracle headroom from `12.30%` to **`17.28%`** (`3.7970 / 4.59 µV`) and placing all 66 SLA metrics cleanly at **`16.07%–34.32%`** headroom.
  2. **Timeout hardening in `tests/test.sh`**: Wrapped `python3 -I /tests/verify.py` in `timeout -k 10 1170` with structured timeout/crash fallback guaranteeing valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`0.0`).
  3. **Complete Round 1 discrimination matrix**: Re-ran all 6 wrong controls (explicitly including the archived Round 0 winning strategy `r0_winner`) against the final frozen `tests/`, confirming every non-oracle control scores `0.0`.
  4. **Fresh native Harbor 0.28.0 double baseline & Docker cleanup**: Re-ran native Harbor `oracle` (`1.0`, `80/80`, 0 exceptions) and `nop` (`0.0`, `4/5`, 0 exceptions) on the final frozen `tests/`, and removed `bmebench-b-bme-180-naturemachin-cardiac-health-assess:verify`.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- `test.sh` (`chmod +x`): Sets single-threaded BLAS/OMP/MKL/PyTorch env vars, runs `timeout -k 10 1170 python3 -I /tests/verify.py`, cleans temporary directories via `trap cleanup EXIT`, and guarantees valid `results.json` + `reward.txt`.
- `worker.py`: Isolated candidate subprocess (`python3 -I /tests/worker.py`) enforcing strict beat-by-beat zero-lookahead streaming over binary stdio (`B180REQ!`/`B180RSP!`), fresh `DenseHead()` instantiation per recording with `load_state_dict(..., strict=True)`, input immutability checks (`tokens`, `lost`, `ids`, `calibration`), output tensor contract checks (`CPU`, `float32`/`float64`, `[1, 12, 200]`, finite), stdout cleanliness, and worker peak RSS reporting.
- `generator.py`: Deterministic fixed-seed (`BASE_SEED = 202612301`) 3D cardiac dipole + optical PPG forward simulator generating the balanced `4 × 3 × 3 × 16 = 576` recordings × `32` beats (`18,432` committed beats total, `4,608` electrically silent outage beats) strictly per `CONTRACT.md` (Catmull-Rom + linear effort interpolation, `h_n = 0.8 h_{n-1} + 0.2 e_n`, piecewise knots, ascending-ID two-axis rotation `G * diag(1+δ₁, 1+δ₂) * R(θ)`, shared optical gain, 2 unannounced placement changes, 4 disjoint 2-beat electrical outages, retained QRS patches `2,3` outside bursts, retained PPG patches `3..6`, pre-encode packet zeroing, and channel ID permutations).
- `verify.py`: Evaluates **7 hidden verification families** (**80 mandatory checks total**):
  1. `integrity_and_interface` (6 checks): Exact SHA-256 of `network/__init__.py`, `network/backbone.py`, `network/receiver.npy`; exact SHA-256 of the immutable first 35 lines of `network/model.py`; contract zero-calibration smoke probe; full 18,432-beat streaming completion.
  2. `physical_invariants` (3 checks): Amplitude bounds `|X| <= 4.0 mV` across all beats; Einthoven & Goldberger limb identities `<= 1e-5 mV` across all beats and across all 4,608 outage beats.
  3. `causality_and_interventions` (3 checks): Across 4 diverse recordings spanning all lead pairs, contact regimes, and activity regimes (re-run after the full 576-recording stream to also verify cross-recording isolation): exact fresh-instance 4-beat prefix replay, `zero_tokens` intervention, and `zero_readout` (`weight=0, bias=0`) intervention.
  4. `lead_pair_regimes` (24 checks): 4 lead pairs (`I + V2`, `II + V2`, `I + II`, `V2 + V5`, 144 subjects each) × 6 axes (`Wave`, `Slope`, `Excursion`, `ST`, `T`, `Outage`).
  5. `contact_stress_regimes` (18 checks): 3 contact regimes (`Rotation`, `Motion`, `Loss`, 192 subjects each) × 6 axes.
  6. `activity_stress_regimes` (18 checks): 3 effort/activity regimes (`Gradual`, `Moderate`, `Brisk`, 192 subjects each) × 6 axes.
  7. `pooled_and_resource_budgets` (8 checks): 6 unweighted pooled SLA ceilings + wall-clock budget (`<= 1170 s`) + combined parent+worker peak RSS budget (`<= 3072 MiB`).

## 3. Round 1 Discrimination Control Matrix

All control artifacts are stored privately under `authoring/bme-180-naturemachin-cardiac-health-assess/b-controls/r1/` (and archived Round 0/1 baselines under `a-controls/`), evaluated inside isolated `--cpus=2 --memory=4g` Docker containers against the final frozen `tests/`.

| Control / Candidate | Reward | Pass / Total | Failed Families | Wave (`<=10.23`) | Slope (`<=6.28`) | Exc (`<=35.76`) | ST (`<=6.54`) | T (`<=4.41`) | Outage (`<=20.06`) | Runtime (s) | Peak RSS (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **80 / 80** | **0** | **8.43** | **4.79** | **25.32** | **4.66** | **3.41** | **15.77** | **61.05** | **1200.0** |
| Control 1: `nop` (Harbor) | 0.0 | 4 / 5 | 1 (`integrity_and_interface`) | — | — | — | — | — | — | 0.81 | — |
| Control 2: `ctrl2_bypass` (ignores receiver/tokens) | 0.0 | 12 / 80 | 5 (`causality_and_interventions` + all 4 SLA) | 66.52 | 42.71 | 146.46 | 16.73 | 37.09 | 66.15 | 30.73 | 1014.4 |
| Control 3: `ctrl3_decoupled_static` (ignores coupling/adaptation) | 0.0 | 12 / 80 | 5 (`causality_and_interventions` + all 4 SLA) | 51.56 | 33.73 | 101.08 | 22.53 | 21.33 | 51.66 | 32.78 | 1013.1 |
| Control 4: `ctrl4_strong_competent` (streaming warp/gain/rotation baseline) | 0.0 | 71 / 80 | 4 (all 4 SLA families; 9 checks on `Wave` + `Excursion`) | 10.57 | 5.73 | 35.52 | 5.69 | 4.22 | 18.26 | 46.45 | 1195.4 |
| Control 5: `a_strong_competent` (competent multi-stage baseline) | 0.0 | 71 / 80 | 4 (all 4 SLA families; 9 checks on `ST` + `T`) | 9.18 | 4.88 | 26.86 | 6.23 | 4.57 | 16.19 | 100.11 | 1206.0 |
| Control 6: `r0_winner` (archived Round 0 winning strategy) | 0.0 | 14 / 80 | 4 (all 4 SLA families; all 66 SLA checks failed) | 26.58 | 16.63 | 73.94 | 12.44 | 15.34 | 50.76 | 580.32 | 1316.8 |

Key discrimination notes:
- `ctrl4_strong_competent` fails 9 checks across all 4 SLA families (`I + V2:Wave`, `II + V2:Wave`, `II + V2:Excursion`, `Motion:Wave`, `Motion:Excursion`, `Loss:Wave`, `Moderate:Wave`, `Brisk:Wave`, `Pooled:Wave`).
- `a_strong_competent` fails 9 checks across all 4 SLA families (`I + II:ST`, `I + II:T`, `Rotation:ST`, `Rotation:T`, `Loss:T`, `Gradual:T`, `Moderate:T`, `Brisk:T`, `Pooled:T`).
- `r0_winner` (exact archived Round 0 winning solver) passes integrity, physics, causality, and interventions (14/14 non-SLA checks) but fails **66 / 66** SLA checks across all 4 SLA families (`reward.txt = 0.0`).

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker` against the final frozen `tests/`:
- **`oracle`** (`synth/b-verify-jobs/bme-180-naturemachin-cardiac-health-assess-oracle/bme-180-naturemachin-cardiac-hea__TMB7CTD`):
  - `reward.txt = 1.0`, `exception_info = null`, `80 / 80` checks passed.
  - Verifier runtime: **`61.053 s`** (`verifier.timeout_sec = 1200.0 s` = **19.7×** oracle verify time; internal `1170 s` = **19.2×**).
  - Combined peak RSS: **`1200.02 MiB`** (`parent 512.17 MiB + worker 687.85 MiB <= 3072 MiB`).
- **`nop`** (`synth/b-verify-jobs/bme-180-naturemachin-cardiac-health-assess-nop/bme-180-naturemachin-cardiac-hea__swekLDd`):
  - `reward.txt = 0.0`, `exception_info = null`, `4 / 5` checks passed (`interface:zero_calibration_smoke` failed), runtime `0.808 s`.

### Full 11 × 6 Harbor Oracle Performance & Headroom Table (all 66 metrics `>= 16.07%`)

| Subset | Wave (µV) | Slope (µV/s) | Excursion (µV) | ST (µV) | T (µV) | Outage (µV) |
|---|---:|---:|---:|---:|---:|---:|
| `I + V2` | 8.61 (16.1%) | 4.93 (21.4%) | 24.62 (33.7%) | 4.49 (32.0%) | 3.34 (28.4%) | 16.07 (22.9%) |
| `II + V2` | 8.28 (20.7%) | 4.87 (22.6%) | 25.21 (31.2%) | 4.48 (33.1%) | 3.27 (27.4%) | 15.64 (24.4%) |
| `I + II` | 8.67 (20.1%) | 4.62 (32.7%) | 26.19 (27.7%) | 5.30 (19.9%) | 3.80 (17.3%) | 15.98 (22.6%) |
| `V2 + V5` | 8.17 (21.3%) | 4.74 (24.7%) | 25.26 (31.0%) | 4.35 (34.3%) | 3.23 (26.7%) | 15.38 (25.5%) |
| `Rotation` | 8.19 (18.9%) | 4.69 (25.9%) | 24.80 (31.1%) | 4.59 (26.3%) | 3.36 (22.3%) | 15.82 (22.3%) |
| `Motion` | 8.58 (20.9%) | 4.88 (25.2%) | 25.88 (30.5%) | 4.78 (32.0%) | 3.41 (27.6%) | 15.72 (23.8%) |
| `Loss` | 8.52 (18.9%) | 4.80 (25.5%) | 25.28 (31.2%) | 4.61 (29.8%) | 3.46 (23.8%) | 15.77 (23.8%) |
| `Gradual` | 8.03 (20.2%) | 4.52 (26.1%) | 24.79 (32.1%) | 4.46 (32.4%) | 3.42 (24.3%) | 14.30 (24.1%) |
| `Moderate` | 8.37 (20.4%) | 4.75 (26.0%) | 25.13 (30.9%) | 4.77 (28.9%) | 3.35 (24.4%) | 15.88 (23.2%) |
| `Brisk` | 8.90 (18.3%) | 5.11 (24.6%) | 26.04 (29.9%) | 4.74 (30.3%) | 3.46 (23.1%) | 17.12 (22.7%) |
| `Pooled` | 8.43 (17.6%) | 4.79 (23.7%) | 25.32 (29.2%) | 4.66 (28.8%) | 3.41 (22.7%) | 15.77 (21.4%) |

- **Minimum headroom across all 66 SLA checks**: **`16.07%`** (`sla:I + V2:Wave` = `8.6112 / 10.26 µV`), followed by **`17.28%`** (`sla:I + II:T` = `3.7970 / 4.59 µV`).
- **Maximum headroom across all 66 SLA checks**: **`34.32%`** (`sla:V2 + V5:ST` = `4.3543 / 6.63 µV`).

## 5. Verdict

All Role C Round 1 repair items are resolved: all 66 SLA oracle headrooms exceed `15%` (`16.07%–34.32%`), `tests/test.sh` enforces `timeout -k 10 1170`, all 6 wrong controls (including `r0_winner` and two distinct strong competent baselines) score `0.0`, fresh native Harbor 0.28.0 receipts confirm `oracle = 1.0` (`80/80`) and `nop = 0.0` (`4/5`) with `0` exceptions, and all residual `bmebench-b-bme-180-naturemachin-cardiac-health-assess:*` Docker images have been removed. Status: **`ready_for_c`**.
