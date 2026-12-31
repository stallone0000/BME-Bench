# Role B Blind Independent Verifier Report — `bme-217-neurips-brainomni-a-brain-foundati`

## 1. Verdict: `ready_for_c`

Following Role A's one-pass repair of `solution/spatial.inc`, `solution/codec.inc`, and the tightened ceilings in `environment/CONTRACT.md`, all Day-1 anonymity, upstream-authenticity, blind-independence, wrong-control discrimination, and native Harbor 0.28.0 double-baseline gates pass cleanly:

- **Zero provenance/anonymity leaks** across `instruction.md`, `task.toml`, and `environment/**` (verified by grep audit; only the required institutional MIT notices in `environment/LICENSE` remain intact).
- **Real-BME-Systems authenticity verified**: built directly on upstream mixed EEG/MEG spatial forward/backward attention (`ForwardSolution` / `BackWardSolution` in `spatial.py`), 4-stage binary-sign residual vector quantization (`EuclideanCodebook` / `RVQ` in `codec.py`), `device.field`, and `losses.py`.
- **`environment/Dockerfile`** uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and snapshots frozen modules to `/opt/array/`.
- **Verifier integrity confirmed**: re-running Role B's independent blind solver (`c0_blind_independent_opt`) against `tasks/.../tests/grade.py` reproduces the exact same 13-regime and pooled metrics to 12 decimal places (`rms_z=0.054514`, `rms_h=0.048370`, `mae_p=0.146491`, `mae_f=0.083118`, `mae_d=0.179273`), confirming all 13 hidden regimes, seeds, and generative physics remained completely untouched and strictly synced to the tightened ceilings in `environment/CONTRACT.md`.
- **Native Harbor 0.28.0 double baseline**:
  - `oracle`: **`reward = 1.0`** (`82/82` pass, `0` fail, `0` Harbor exceptions), verifier elapsed `117.789 s` (`5.09×` margin under `verifier.timeout_sec = 600.0 s`), worker peak RSS `569.1 MiB <= 3072 MiB`, with **all 5 pooled axes (`+18.96%` to `+20.20%`)** and **all 5 worst-regime axes (`+18.62%` to `+23.97%`)** squarely in the `15%–24%` fair oracle headroom sweet spot.
  - `nop`: **`reward = 0.0`** (`12/82` pass, `70` fail, `0` Harbor exceptions), verifier elapsed `23.958 s`.
- **Wrong-control discrimination**: **7 out of 7** independent wrong controls fail `0.0` decisively, including 4 distinct strong classical/partial baselines (`c4a_strong_huber_lsca`, `c4b_optrec_lsca_codec`, `c4c_optrec_lsca_delta_codec`, `c4d_group_huber_optcodec`), while the independent blind reference (`c0_blind_independent_opt`) passes `1.0` (`82/82`).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files under `tasks/bme-217-neurips-brainomni-a-brain-foundati/tests/` (no `tests/Dockerfile`, Harbor 0.28.0 main-container mount):
- `test.sh` (`chmod +x`): enforces 2-thread BLAS/PyTorch caps, cleans temporary directories via `trap cleanup EXIT`, runs `/tests/grade.py`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on candidate crash/timeout.
- `grade.py`: deterministic, offline verifier (`allow_internet = false`) synthesizing 13 equally weighted clinical/physical regimes × 6 independent recordings = **78 scored recordings** + 3 boundary/edge probes + cross-worker & post-batch determinism/stateless isolation probe (**82 mandatory pass/fail checks across 17 families**).
- `worker_harness.py`: runs the freshly assembled worker (`/opt/array/{device,losses,run}.py` + extracted `# BEGIN EDIT` ... `# END EDIT` regions from `/workspace/{spatial,codec}.py`) as unprivileged user `nobody` (`UID 65534`) inside a read-only (`0555`) directory with `/workspace` stripped from `sys.path`, checking zero stdout printing, zero input/leadfield mutation, and genuine execution via `run.run` + `device.field` (`ForwardSolution`).

### Hidden Test Families (`17` Families, `82` Mandatory Checks)
1. `code_integrity_and_assembly` (4 checks): byte-identical code outside `# BEGIN EDIT` / `# END EDIT`, AST single-method signature with 4-space indentation and zero decorators, untouched `/workspace/{device,losses,run}.py`, and unprivileged execution through `run.run` + `device.field`.
2. `interface_hard_limits_and_purity` (4 checks): finite `float64` `Z` of shape `(16, 512)` with `|Z| <= 10`, legal `int64` `words` of shape `(16, 64, 4)` with valid stages `0..3` (stage 3 only when stage 2 present) and `optional_bytes <= budget`, zero input mutation, zero stdout printing, and cross-process / post-batch determinism (`rtol=1e-11, atol=1e-11` for `Z`; exact equality for `words`) and stateless isolation.
3. **Thirteen Equally Weighted Adversarial Regimes (`R01`–`R13`, 65 checks = 13 × 5 metrics)**:
   - `R01_nominal_balanced`: Balanced mixed array `(22 EEG, 21 grad, 21 mag)`, standard 1–44 Hz spectra, moderate memory (`tap 0.12–0.35`, `lag 1–3`), 12% erasures, 22% faults (`tau 0.6–1.5`), budget `1120–1216`.
   - `R02_high_memory_lag`: Heavy sensor memory (`tap 0.35–0.48`, `lag 1–4`) with fast beta/gamma neural content (up to 54 Hz).
   - `R03_severe_broadband_ref`: Extreme drifting + broadband per-type reference (`drift ~15`, `broadband std ~9`, varying every sample).
   - `R04_heavy_block_faults`: Dense severe 16-sample block contact faults (`38%` of delivered blocks, strictly `< 50%`; `tau in [0.9, 2.0]`).
   - `R05_subtle_mod_faults`: High-rate subtle/moderate block faults (`36%` delivered blocks, `tau in [0.5, 0.9]`).
   - `R06_heavy_burst_erasures`: Bursty multi-block packet losses (`28%` erasure rate, runs of 2–4 contiguous blocks) with `tap 0.20–0.42`.
   - `R07_tight_budget_1024`: Hard minimum capacity (`budget = 1024`) with heterogeneous source sensitivity (`col_sp = 2.2`).
   - `R08_high_budget_broadband`: Broadband neural spectra (up to 60 Hz, steep `ΔY`), high budget `1312–1440`.
   - `R09_narrowband_sparse`: Sparse narrowband oscillatory rhythms (~75% exact-zero DCT bins), stressing `MAE(|F(P)| - |F(Y)|)`.
   - `R10_eeg_dominant_mix`: Skewed sensor mix `(40 EEG, 12 grad, 12 mag)`.
   - `R11_meg_dominant_mix`: Skewed sensor mix `(10 EEG, 27 grad, 27 mag)`.
   - `R12_clustered_absent_H`: Spatially clustered 16-channel outage (`H` concentrated in one hemisphere quadrant) stressing `RMS(L_H (Z - J))`.
   - `R13_deep_hetero_combined`: Combined stress with 3.3× heterogeneous background `sigma`, correlated dipole geometry (`cond 6–8`), `tap 0.25–0.45`, 28% faults, 16% erasures.
4. `pooled_sla_and_resource_budget` (6 checks): arithmetic mean of all 13 regime scores against the 5 pooled ceilings (`0.0645`, `0.0575`, `0.172`, `0.0975`, `0.208`) plus worker peak RSS `<= 3072 MiB`.
5. `boundary_and_edge_cases` (3 checks — hard-limits & stability only, excluded from 13-regime mean): `tap in {0.0, 0.5}` + `lag in {1, 4}` + `budget = 1024`; ultra-sparse 12-bin PSD + `budget = 1536`; zero-fault clean recording.

---

## 3. Wrong-Control & Baseline Discrimination Matrix

All runs executed on 2 CPUs (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`) against the frozen `/tests/test.sh` verifier. Control scripts and raw JSON results are stored privately in `authoring/bme-217-neurips-brainomni-a-brain-foundati/b-controls/`.

| Candidate / Control | Description | Reward | Pass / Total | Failed Families | Time (s) | Peak RSS (MiB) | Pooled `rms_z` (≤0.0645) | Pooled `rms_h` (≤0.0575) | Pooled `mae_p` (≤0.172) | Pooled `mae_f` (≤0.0975) | Pooled `mae_d` (≤0.208) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | Repaired Role A oracle (`solve.sh`) | **1.0** | **82/82** | 0 | 117.8 | 569.1 | **`0.05178`** (+19.7%) | **`0.04589`** (+20.2%) | **`0.13939`** (+19.0%) | **`0.07868`** (+19.3%) | **`0.16772`** (+19.4%) |
| **`c0_blind_independent_opt`** | Role B independent blind solver (block-EM + joint L2/L1 field RVQ) | **1.0** | **82/82** | 0 | 50.7 | 558.3 | **`0.05451`** (+15.5%) | **`0.04837`** (+15.9%) | **`0.14649`** (+14.8%) | **`0.08312`** (+14.8%) | **`0.17927`** (+13.8%) |
| **Harbor `nop`** | Untouched starter workspace via Harbor | **0.0** | **12/82** | 14 | 24.0 | 528.7 | `1.00032` (FAIL) | `1.09225` (FAIL) | `2.25715` (FAIL) | `0.43373` (FAIL) | `0.35193` (FAIL) |
| **`c1_nop`** | Untouched starter workspace (manual container) | **0.0** | **12/82** | 14 | 5.2 | 528.2 | `1.00032` (FAIL) | `1.09225` (FAIL) | `2.25715` (FAIL) | `0.43373` (FAIL) | `0.35193` (FAIL) |
| **`c2_standalone_bypass`** | External helper module in `/workspace` (bypass) | **0.0** | **3/4** | 1 | 1.0 | — | blocked (`ModuleNotFoundError`) | — | — | — | — |
| **`c3_decoupled_nomem_unif`** | Ignores sensor memory (`tap=0`) + uniform source RVQ | **0.0** | **12/82** | 14 | 32.2 | 557.5 | `0.31013` (FAIL) | `0.31604` (FAIL) | `0.28966` (FAIL) | `0.12784` (FAIL) | `0.27424` (FAIL) |
| **`c4a_strong_huber_lsca`** | Strong classical baseline (exact `M`/ref/DCT + sample Huber IRLS + `L`-weighted scalar RVQ) | **0.0** | **24/82** | 14 | 19.6 | 554.0 | `0.16862` (FAIL) | `0.14955` (FAIL) | `0.18795` (FAIL) | `0.10579` (FAIL) | `0.23199` (FAIL) |
| **`c4b_optrec_lsca_codec`** | Near-Bayes block-EM recover + `L`-weighted scalar RVQ (no field-domain joint opt) | **0.0** | **69/82** | 12 | 42.8 | 557.8 | `0.05451` (PASS) | `0.04837` (PASS) | `0.16722` (PASS) | `0.09779` (**FAIL**) | `0.22529` (**FAIL**) |
| **`c4c_optrec_lsca_delta_codec`** | Near-Bayes block-EM recover + `L`-weighted time+delta scalar knapsack RVQ (no cross-source Gram opt) | **0.0** | **75/82** | 7 | 46.6 | 557.7 | `0.05451` (PASS) | `0.04837` (PASS) | `0.16790` (PASS) | `0.09701` (PASS) | `0.21748` (**FAIL**) |
| **`c4d_group_huber_optcodec`** | Classical 16-sample block RMS Huber IRLS recover + full joint field-domain RVQ codec | **0.0** | **57/82** | 13 | 173.3 | 576.4 | `0.11073` (**FAIL**) | `0.09816` (**FAIL**) | `0.15496` (PASS) | `0.08622` (PASS) | `0.18193` (PASS) |

Every wrong control fails across multiple families/regimes (`c4a` fails all 5 pooled axes and 14 families; `c4b` fails 12 families on `mae_f` and `mae_d`; `c4c` fails 7 families on `mae_d`; `c4d` fails 13 families on `rms_z` and `rms_h`), proving that **both** principled 16-sample block-EM fault inference in `recover` **and** cross-source/temporal field-domain joint discrete optimization in `pack` are strictly necessary to pass.

---

## 4. Harbor 0.28.0 Oracle Runtime & Headroom Summary

- **Oracle job**: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-oracle` (`reward = 1.0`, `0` exceptions, verify time `117.789 s`, `verifier.timeout_sec = 600.0 s` -> **`5.09×`** margin `>= 4×`, peak RSS `569.1 MiB <= 3072 MiB`).
- **NOP job**: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-nop` (`reward = 0.0`, `0` exceptions, verify time `23.958 s`).

### Pooled & Worst-Regime Oracle Headroom Table

| Metric | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime Oracle | Worst Regime | Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| `rms_z` | `0.051775` | `0.064500` | **+19.73%** | `0.062195` | `R13_deep_hetero_combined` | `0.081800` | **+23.97%** |
| `rms_h` | `0.045885` | `0.057500` | **+20.20%** | `0.063883` | `R12_clustered_absent_H` | `0.078500` | **+18.62%** |
| `mae_p` | `0.139390` | `0.172000` | **+18.96%** | `0.144141` | `R07_tight_budget_1024` | `0.182000` | **+20.80%** |
| `mae_f` | `0.078680` | `0.097500` | **+19.30%** | `0.083327` | `R09_narrowband_sparse` | `0.104000` | **+19.88%** |
| `mae_d` | `0.167724` | `0.208000` | **+19.36%** | `0.172954` | `R01_nominal_balanced` | `0.218000` | **+20.66%** |

All five pooled axes (`+18.96%`–`+20.20%`) and all five worst-regime axes (`+18.62%`–`+23.97%`) sit cleanly within the `15%–24%` fair headroom band. Docker image `bmebench-b-bme-217-neurips-brainomni-a-brain-foundati:verify` was removed cleanly with zero orphaned containers.
