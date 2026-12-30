# Role B Independent Blind Verification Report — `bme-173-naturemachin-versatile-cardiovascu`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, calibrated, and froze the entire hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/candidate_worker.py`, `tests/ref_core.py`, `tests/hidden_workloads.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or any development verifier.
- **Day-1 Anonymity & Asset Checksums**: All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local paths, or mirror leaks found in `instruction.md`, `task.toml`, or `environment/**` (upstream MIT `LICENSE` intact). `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` and default root user.
- **Real-BME-Systems Authenticity**: Verified authentic upstream four-slot cardiovascular diffusion waveform network (`network.Backbone` + `weights.bin`, 102,467 float32 parameters, physiological R-peak trigger at sample 14, ABP/PPG pulse-transit timing, `(mmHg-95)/32` arterial pressure encoding) coupled to a realistic streaming cardiac telemetry system (6-step deterministic diffusion trajectory for translation & gap restoration, semi-Markov contact aging & preset switching, previous-raw-buffer tap memory, backlog RF pickup & retry-burst coupling, event-encoder charge shunt diversion & delayed late bit, diagnostic record buffer conservation, and 10-beat counterfactual single-use reserve forecasting).
- **Contract Clarity**: `CONTRACT.md` is unambiguous and mathematically self-consistent. Independent exact reference filter verified against naive trajectory brute-force enumeration (`max_abs_err = 9.44e-16`) and independent 150,000-rollout Monte Carlo verification of the 10-beat reserve policy (`max_abs_err <= 1.1e-3`).

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-173-naturemachin-versatile-cardiovascu/tests/`)

- **Process Isolation & Strict Online Streaming**: `run_verifier.py` holds all ground truth and streams one observation frame `(y[t], symbols[t])` at a time over a private UNIX `socketpair` to an isolated `candidate_worker.py` subprocess under `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1` with a `550s` watchdog in `test.sh`.
- **10 Hidden Families (31 Mandatory Cases)**:
  1. `integrity` (6 cases): SHA-256 byte-identity of `network.py` and `weights.bin`; `Engine` / `Backbone` CPU interface and exact `weights.bin` + non-persistent buffer equality at entry & exit; forward hook verification (`eval` mode, `>= 6*K*R` batch items covering all 6 diffusion levels `{48, 40, 32, 24, 16, 8}`) on every `generate()` and `start()` call; independent CPU replay (`max_abs_err <= 3e-5`); locked pressure bank clinical bounds `[25, 230]` mmHg across all ABP deployments.
  2. `calibration` (6 cases, exact conditional posterior tolerance `<= 2e-5` on `mass` and `risk` at every step):
     - `cal_01_translation_shunt_latebit` (`P->E`, `K=3,R=2,G=2,D=2,H=2,Q=5,W=2,B=4,T=6`)
     - `cal_02_restoration_gap_pressure` (`PBE->B`, split gap `[0:8,22:38,58:64]`, `D=3,Q=6,W=3,B=3,T=6`)
     - `cal_03_boundary_q2_w1_h1` (`B->E`, forced contact exit every beat `H=1`, binary charge `Q=2`, `W=1`, `dump=[0,1]`)
     - `cal_04_boundary_q7_w4_h3_equal_atlas` (`PBE->P`, `Q=7,W=4,H=3,D=3`, identical-looking atlas candidates `0` & `1` disambiguated by event link/priors)
     - `cal_05_perm_and_prefix_of_cal_01` (permuted episodes `[2,0,3,1]`, identical prefix `t=0..2`, diverged suffix `t=3..5`)
     - `cal_06_repeat_reset_of_cal_01` (exact repetition of `cal_01` after `cal_02..cal_05`)
  3. `invariants` (4 cases, `<= 1e-12`): `generate` vs `start` equality; full state reset & determinism (`cal_06` vs `cal_01`); episode permutation invariance & causal zero-lookahead prefix invariance (`cal_05` vs `cal_01`); no output array aliasing/mutation across subsequent calls + read-only input array enforcement + output dtype/shape/probability bounds (`[0,1]`, sum within `1e-6`).
  4. `regime_cross_modal_shunt_coupled` (2 cases, `B=1024, T=16`): `P->E`, `E->P`
  5. `regime_hypertensive_pressure_synthesis` (2 cases, `B=1024, T=16`): `PE->B`, `E->B`
  6. `regime_burst_correlated_multilead` (2 cases, `B=1024, T=16`): `B->E`, `BE->P`
  7. `regime_gap_restoration_dropout` (2 cases, `B=1024, T=16`): `PE->E`, `B->B`
  8. `regime_multimodal_trilead_drift` (2 cases, `B=1024, T=16`): `PBE->P`, `PBE->B`
  9. `regime_erasure_heavy_low_snr` (2 cases, `B=1024, T=16`): `P->P`, `PBE->E`
  10. `pooled_and_resources` (3 cases): Pooled 6-axis average across all 12 routes vs `CONTRACT.md` Pooled ceilings; wall inference budget `<= 420s`; worker peak RSS `<= 3072 MiB`.

---

## 3. Wrong-Control Discrimination Matrix

All wrong controls were stored privately in `authoring/bme-173-naturemachin-versatile-cardiovascu/b-controls/` and executed against the frozen `tests/test.sh`:

| Control | Description | Cases Passed | Cases Failed | Families Failed | Pooled Loss / Ceiling Ratios (`Lead, Targ, Ener, Chrg, Jnt, Fcst`) | Reward |
|---|---|---:|---:|---:|---|---:|
| `ctrl1_nop` | Untouched starter `engine.py` (`NotImplementedError`) | 2 / 13 | 11 | 3 / 3 executed | N/A (raises on `generate`) | **0.0** |
| `ctrl2_standalone_bypass` | Compilable bypass ignoring `diffmodel` (linear probe interp + uniform probs) | 10 / 31 | 21 | 9 / 10 (fails hooks, replay, cal, all 6 regimes, pooled) | `1.424, 0.935, 2.598, 2.226, 3.691, 6.990` | **0.0** |
| `ctrl3_decoupled_static` | Exact 6-step `diffmodel` + static single-frame Gaussian likelihood, uniform `q`, naive risk | 12 / 31 | 19 | 8 / 10 (fails cal, all 6 regimes, pooled) | `1.223, 0.924, 2.281, 2.226, 3.520, 2.479` | **0.0** |
| `ctrl4_strong_competent_baseline` | Bug-free exact `diffmodel` + full exact HMM over `(g,d,h,k,r,q,a,z)` omitting shunt `dump`, `tap`, `pickup`, `retry`, and single-use `reserve` | 12 / 31 | 19 | 8 / 10 (fails 6/6 cal, 12/12 routes across all 6 regimes, 5/6 pooled axes) | `1.198, 0.882, 2.051, 3.061, 9.263, 2.343` | **0.0** |
| `ctrl5_strong_exact_except_tap_retry_reserve` | Ultra-strong partial baseline: exact `diffmodel`, `dump`, `late_bit`, `cov`, `cardio`, `hazard`, `switch`, omitting only `tap`, `pickup`, `retry`, and `reserve` | 12 / 31 | 19 | 8 / 10 (fails 6/6 cal, 12/12 routes across all 6 regimes, pooled `Forecast`) | `0.708, 0.823, 0.609, 0.797, 0.813, 1.707` | **0.0** |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, `31/31` pass, `0` Harbor exceptions, total job runtime `37s` (`workload_gen_sec = 2.675s`, `wall_inference_sec = 18.900s`, verify total `21.575s` vs `timeout_sec = 600.0s` → **27.8× timeout margin**, well above `>= 4×`), `peak_rss_mib = 647.96 MiB` (`<= 3072 MiB`).
  - Calibration agreement across all 6 streams: `max_mass_abs_err <= 3.66e-15`, `max_risk_abs_err <= 6.66e-16` (tolerance `2e-5`).
  - Path replay across all 18 deployments: `max_abs_err = 8.34e-7` (tolerance `3e-5`).
  - Locked pressure clinical bounds: `[58.594, 148.913]` mmHg (within `[25, 230]` mmHg).
  - Determinism / reset / permutation / prefix / anti-aliasing: `0.0` exact difference (tolerance `1e-12`).
- **Harbor `nop`**: `reward = 0.0`, `2/13` pass (`11` fail), `0` Harbor exceptions, total job runtime `18s`.

### Oracle Scores & Headroom Across All 78 Continuous SLA Cells

| Route | Lead (HR%) | Target (HR%) | Energy (HR%) | Charge (HR%) | Joint (HR%) | Forecast (HR%) | Min HR% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P->E` | `0.0809` (33.5%) | `0.2015` (18.9%) | `0.0132` (64.9%) | `0.0550` (49.6%) | `0.7883` (36.7%) | `0.0678` (35.7%) | **18.9%** |
| `E->P` | `0.0890` (24.9%) | `0.2742` (16.5%) | `0.0272` (48.5%) | `0.0797` (18.5%) | `0.9949` (22.2%) | `0.0723` (23.9%) | **16.5%** |
| `PE->B` | `0.0587` (52.8%) | `0.3748` (19.8%) | `0.0281` (37.6%) | `0.0398` (22.9%) | `0.5477` (16.8%) | `0.0773` (16.3%) | **16.3%** |
| `B->E` | `0.1232` (30.4%) | `0.2120` (17.1%) | `0.0147` (44.5%) | `0.0681` (32.2%) | `0.8131` (28.5%) | `0.0680` (36.7%) | **17.1%** |
| `BE->P` | `0.1108` (27.5%) | `0.2138` (22.0%) | `0.0201` (35.8%) | `0.0421` (16.9%) | `0.4762` (16.7%) | `0.0478` (27.8%) | **16.7%** |
| `E->B` | `0.0844` (23.1%) | `0.3384` (20.6%) | `0.0496` (44.9%) | `0.0913` (17.5%) | `1.0993` (28.7%) | `0.1119` (22.0%) | **17.5%** |
| `PE->E` | `0.0588` (37.9%) | `0.2478` (19.5%) | `0.0116` (57.8%) | `0.0547` (32.5%) | `0.6233` (24.5%) | `0.0442` (52.5%) | **19.5%** |
| `B->B` | `0.1516` (20.1%) | `0.3962` (17.7%) | `0.0826` (20.9%) | `0.1066` (19.9%) | `1.4770` (21.1%) | `0.0958` (19.4%) | **17.7%** |
| `PBE->P` | `0.0758` (26.5%) | `0.1863` (19.6%) | `0.0140` (37.1%) | `0.0438` (19.5%) | `0.4435` (29.8%) | `0.0769` (24.5%) | **19.5%** |
| `PBE->B` | `0.0917` (31.9%) | `0.2538` (21.5%) | `0.0446` (36.1%) | `0.0857` (16.6%) | `1.0414` (21.9%) | `0.0656` (27.6%) | **16.6%** |
| `P->P` | `0.0446` (59.4%) | `0.2783` (21.2%) | `0.0206` (64.0%) | `0.0952` (29.1%) | `1.3128` (16.9%) | `0.0835` (32.7%) | **16.9%** |
| `PBE->E` | `0.0707` (26.7%) | `0.2170` (19.2%) | `0.0110` (38.9%) | `0.0475` (21.9%) | `0.4909` (31.3%) | `0.0607` (39.9%) | **19.2%** |
| **Pooled** | `0.0867` (**30.8%**) | `0.2662` (**17.9%**) | `0.0281` (**41.0%**) | `0.0675` (**24.0%**) | `0.8424` (**23.0%**) | `0.0727` (**28.2%**) | **17.9%** |

**Global minimum oracle headroom across all 78 continuous SLA cells: `16.30%`** (fair `>= 15%` headroom on every single cell; binding axes squarely in the `16.3%–24.0%` sweet spot).

## 5. Verdict
`ready_for_c` — all Day-1 anonymity, biomedical authenticity, independent verifier, wrong-control discrimination (5/5 controls fail `0.0`), and native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) checks passed.
