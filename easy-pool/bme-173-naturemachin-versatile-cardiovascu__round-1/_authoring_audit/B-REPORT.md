# Role B Independent Blind Grader Report — `bme-173-naturemachin-versatile-cardiovascu`

## 1. Pre-Check & Blind Independence Audit
- **Strict Blind Independence**: Designed, implemented, calibrated, and froze the entire hidden verifier (`tests/test.sh`, `tests/grade.py`, `tests/worker.py`, `tests/reference.py`, `tests/workloads.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or any pre-existing development verifier files.
- **Day-1 Anonymity & Provenance**: Byte/string scan across `instruction.md`, `task.toml`, `environment/**` (including `weights.bin`), and the new `tests/**` found zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks. All SHA-256 hashes match `PUBLIC-HANDOFF.md` verbatim.
- **Container & Real-BME-Systems Authenticity**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` with default root user and single-threaded numerical env vars. The task operates directly on the real frozen 4-slot cardiovascular diffusion network (`network.py` + 409 KiB `weights.bin`) for cross-modality PPG/ABP/ECG translation and missing-segment restoration coupled to a causal streaming two-link cardiac telemetry receiver with charge-conserving event encoding, shared burst noise, semi-Markov contact aging, previous-raw-buffer tap memory, and 5-beat first-hitting-time traffic risk forecasting.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically complete across all equations, array dtypes/shapes, normalization tolerances, replay tolerances, and 78 deployment ceilings.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Main-Container Isolated Process Design**: `tests/test.sh` runs under a 550s internal watchdog (`timeout -k 10 550`, within `task.toml`'s 600s outer timeout), single-threaded BLAS/OpenMP/Torch (`*_NUM_THREADS=1`), and `trap cleanup EXIT`. `tests/grade.py` spawns `worker.py` (copied to a fresh `mktemp -d` with `/tests` excluded from `sys.path` and `cwd=/workspace`) and streams **one frame at a time** over a binary pipe so zero-lookahead causality is enforced at the OS process boundary.
- **7 Independent Adversarial Families (163 Total Hidden Cases)**:
  1. `F1_integrity_and_anti_bypass` (43 cases): Byte-identical SHA-256 verification of `network.py` and `weights.bin`; `Engine` subclassing `nn.Module` with CPU frozen `network.Backbone` in eval mode (weights verified before and after full run); PyTorch forward hook on `model.diffmodel` verifying `>= 6 * K * R` batch items in eval mode covering all 6 diffusion levels `{48, 40, 32, 24, 16, 8}` on direct `generate(packet)` and every `start(packet)`; `start(packet) == generate(packet)`; byte-level read-only immutability of all input arrays.
  2. `F2_waveform_bank_and_physiology` (25 cases): Independent CPU reference replay across all 7 states (`0..6`) of every calibration stream, direct `generate()`, and all 12 deployment routes (`max_abs_err <= 3e-5`, no gap overwrite inside returned `paths`), plus physiological arterial pressure decode check (`[25, 230]` mmHg inclusive on locked bank) across all 5 pressure-target streams/routes (`cal_rest_pressure`, `PE->B`, `E->B`, `B->B`, `PBE->B`).
  3. `F3_exact_calibration_and_reset` (7 cases): 6 small calibration streams (`B <= 4, K <= 3, R <= 2, T = 6`) verifying exact normalized `mass` and `risk` agreement (`<= 2e-5`) against an independent zero-underflow exact Bayesian filter & 5-step DP forecaster, covering:
     - `cal_coupled_trans` (`P->E`, `G=2, D=3, H=3, Q=5`): full coupled dynamics (`tap`, shared burst `u`, cross-lead correlated `cov`, semi-Markov `hazard` hitting `H-1`, contact-triggered `switch` indexed by new contact, phase wrapping).
     - `cal_rest_pressure` (`PBE->B`, `C=3, N=48, Q=6, alarm=3`): restoration gap, extreme `index` endpoints `0` and `62`, negative/positive `delay` boundaries, pressure bounds.
     - `cal_equal_candidates` (`E->P`, `Q=4, alarm=1`): identical `atlas[0] == atlas[1]` kept distinct via `init`/`cardio` and event-link encoding.
     - `cal_edge_charge_erasure` (`B->B`, `Q=2, alarm=4`): minimum capacity `Q=2`, max `alarm=4`, injected all-erasure (`symbol=2`) and bit-flip frames.
     - `cal_isolation_and_prefix` (`P->E`): permuted episodes `[2, 0, 1, 3]` with episode 3 perturbed only for `t >= 3`.
     - `cal_reset_determinism` (`P->E`): exact repetition of `cal_coupled_trans` after intervening streams, verifying `<= 1e-12` reset identity on `paths`, `mass`, and `risk`.
  4. `F4_causal_streaming_and_immutability` (8 cases): Per-step read-only input check and non-mutation of previously returned `(mass_t, risk_t)` arrays across subsequent `step()` calls on all 6 calibration streams, plus episode-isolation/row-order invariance (`<= 1e-12`) and causal zero-lookahead prefix invariance (`t=0,1,2` identical when `t >= 3` diverges).
  5. `F5_translation_deployments` (36 cases): 6 independent synthetic physiological translation routes (`P->E`, `E->P`, `PE->B`, `B->E`, `BE->P`, `E->B`), `B = 1024` episodes × `16` frames each, scored on all 6 axes (`Lead`, `Target`, `Energy`, `Charge`, `Joint`, `Forecast`) against the exact inclusive `CONTRACT.md` ceilings.
  6. `F6_restoration_deployments` (36 cases): 6 independent synthetic physiological gap-restoration routes (`PE->E`, `B->B`, `PBE->P`, `PBE->B`, `P->P`, `PBE->E`), `B = 1024` episodes × `16` frames each, scored on all 6 axes against the exact inclusive `CONTRACT.md` ceilings.
  7. `F7_pooled_and_resource_slas` (8 cases): 6 pooled 12-route mean SLAs against `CONTRACT.md` Pooled ceilings, total inference wall-time `<= 420.0s`, and peak RSS memory `<= 3072 MiB` (3 GiB).

## 3. Wrong-Control Discrimination Matrix (5 Controls, All Private in `b-controls/`)
All 5 independent wrong controls were executed cleanly inside Docker (`--cpus=2`) against the frozen verifier:

| Control | Description | Reward | Pass/Total | F1 | F2 | F3 | F4 | F5 (Trans) | F6 (Rest) | F7 (Pool/Res) | Pooled Ratios (L / T / E / C / J / F vs Ceiling) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `engine.py` (`NotImplementedError`) | **0.0** | 3/4 | 3/4 | — | — | — | — | — | — | N/A (crashes on `generate`) |
| `ctrl2_standalone_bypass` | Compilable bypass skipping `self.diffmodel` + uniform outputs | **0.0** | 47/163 | 24/43 | 6/25 | 1/7 | 8/8 | 3/36 | 3/36 | 2/8 | 1.54 / 1.10 / 2.14 / 1.99 / 2.10 / 3.07 |
| `ctrl3_decoupled_naive` | Exact `diffmodel` `generate` + single-frame sampled-only filter, uniform `(r,q)` & static `risk` | **0.0** | 87/163 | 43/43 | 25/25 | 1/7 | 8/8 | 3/36 | 5/36 | 2/8 | 1.26 / 1.01 / 1.81 / 1.99 / 2.68 / 3.07 |
| `ctrl4_strong_competent_baseline` | Exact `diffmodel` `generate` + full `(g,d,h,k,r,q)` HMM (`cardio/hazard/change/switch/gain/delay/cov/gates/link/charge`), omitting `tap`, shared burst `u`, and exact 5-step DP | **0.0** | 110/163 | 43/43 | 25/25 | 1/7 | 8/8 | 18/36 | 12/36 | 3/8 | **1.02** / 0.89 / **1.12** / **1.24** / **1.35** / **1.66** (fails 5/6 pooled axes & 47/78 ceilings) |
| `ctrl5_strong_single_flaw_notap` | 100% exact on every equation (including shared burst `u`, event feedback, exact 5-step DP `risk`), omitting ONLY previous-raw-buffer `tap` memory | **0.0** | 119/163 | 43/43 | 25/25 | 1/7 | 8/8 | 23/36 | 15/36 | 4/8 | **1.01** / 0.89 / **1.11** / **1.22** / **1.34** / 0.97 (fails 4/6 pooled axes & 38/78 ceilings) |

Even the ultra-strong single-flaw control (`ctrl5`) fails **44/163** checks across **4 distinct families** (`F3`, `F5`, `F6`, `F7`) and **4 pooled axes** (`Lead`, `Energy`, `Charge`, `Joint`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `163/163` passed, `0` failed, `0` Harbor exceptions.
  - Verifier total wall time: **`53.036s`** (Harbor `verifier.timeout_sec = 600.0s` = **11.3×** oracle verify time, exceeding the `>= 4×` requirement).
  - Cumulative candidate inference time: **`34.453s`** (`<= 420.0s` SLA, **12.2×** margin).
  - Peak RSS memory: **`746.43 MiB`** (`<= 3072.0 MiB` SLA, **4.1×** margin).
  - Exact calibration agreement across all 6 streams: `max_dm <= 9.99e-16`, `max_dr <= 1.11e-15` (vs `2e-5` ceiling); repeat determinism `0.00e+00`.
  - Worst 4-slot diffusion path replay error across all 19 banks: `6.26e-7` (vs `3e-5` ceiling).
- **Harbor `nop`**: `reward.txt = 0.0`, `3/4` passed (`1` failed), `0` Harbor exceptions, runtime `26s`.

### Oracle Deployment Scores & Headroom Across All 78 Continuous SLAs
Minimum oracle headroom across all 78 continuous SLAs is **`16.53%`** (`BE->P` Charge); binding pooled headrooms are `20.82%` (`Target`) and `23.78%` (`Charge`), cleanly inside the `>= 15%` fair headroom target.

| Route | Lead | Target | Energy | Charge | Joint | Forecast | Min Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| P->E | 0.10330 (21.7%) | 0.18508 (21.9%) | 0.04201 (37.3%) | 0.12354 (20.6%) | 1.97136 (41.4%) | 0.11446 (30.4%) | 20.63% |
| E->P | 0.13325 (29.1%) | 0.14825 (31.8%) | 0.05149 (26.2%) | 0.07742 (30.0%) | 1.23306 (56.5%) | 0.21932 (28.4%) | 26.18% |
| PE->B | 0.11638 (33.2%) | 0.16646 (18.3%) | 0.06088 (24.6%) | 0.06604 (27.8%) | 1.16335 (39.4%) | 0.17454 (28.0%) | 18.32% |
| B->E | 0.20179 (16.8%) | 0.22550 (19.5%) | 0.03468 (35.6%) | 0.08397 (17.6%) | 1.48076 (34.2%) | 0.13210 (20.1%) | 16.84% |
| BE->P | 0.11844 (24.3%) | 0.13128 (21.6%) | 0.04186 (19.0%) | 0.06055 (16.5%) | 1.13568 (28.5%) | 0.17837 (23.2%) | 16.53% |
| E->B | 0.11810 (38.3%) | 0.25259 (22.4%) | 0.07658 (41.1%) | 0.07612 (22.3%) | 1.29472 (36.1%) | 0.23805 (22.1%) | 22.09% |
| PE->E | 0.09827 (18.7%) | 0.19835 (21.1%) | 0.04009 (20.8%) | 0.11137 (20.0%) | 1.76609 (46.7%) | 0.06685 (47.4%) | 18.72% |
| B->B | 0.10441 (25.3%) | 0.22460 (23.5%) | 0.07849 (20.4%) | 0.06235 (26.2%) | 2.02470 (19.5%) | 0.17643 (37.9%) | 19.52% |
| PBE->P | 0.09956 (24.9%) | 0.15691 (21.6%) | 0.04696 (29.2%) | 0.07437 (21.7%) | 1.39667 (35.8%) | 0.13614 (43.4%) | 21.63% |
| PBE->B | 0.11008 (30.3%) | 0.17914 (28.0%) | 0.06317 (33.3%) | 0.05834 (25.2%) | 1.25210 (40.7%) | 0.13952 (34.7%) | 25.18% |
| P->P | 0.06034 (42.4%) | 0.25661 (20.2%) | 0.02736 (66.6%) | 0.04974 (52.3%) | 0.85306 (65.8%) | 0.22825 (19.8%) | 19.83% |
| PBE->E | 0.10850 (21.9%) | 0.18384 (20.7%) | 0.02759 (28.9%) | 0.06924 (25.7%) | 0.95688 (46.8%) | 0.07543 (25.2%) | 20.74% |
| **Pooled** | **0.11437 (25.4%)** | **0.19238 (20.8%)** | **0.04926 (31.7%)** | **0.07609 (23.8%)** | **1.37737 (40.5%)** | **0.15662 (28.0%)** | **20.82%** |

## 5. Verdict
`ready_for_c` — Task and independent blind verifier pass every authenticity, anonymity, discrimination, resource, and Harbor 0.28.0 double-baseline gate.
