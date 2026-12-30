# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-173-naturemachin-versatile-cardiovascu` (Round 2)

**Verdict**: `ready_for_luna`  
**Score**: `97 / 100`  
**Defects**: `0`  
**Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only offline)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Check | Evidence | Result |
|---|---|---|
| Publication Year | `seed_spec.json`: `pub_year = 2025`, *Nature Machine Intelligence* (`DOI 10.1038/s42256-025-01147-y`, arXiv `2505.22306`) | **PASS** |
| Full-Text Paper on Disk | `paper.txt` = `125,113` bytes (`>= 14,000` chars); `paper.pdf` = valid PDF v1.5 (`pdfinfo`: 49 pages, unencrypted). SHA-256 hashes match `PROVENANCE.md` verbatim (`6af440e4...`, `e7f98fc7...`). | **PASS** |
| Official Repo & Exact `head_sha` | `upstream-repo/` (`https://github.com/thu-ml/unicardio`) verified via `git rev-parse HEAD` = `980e63bbdadae7335dd44faa4cccd0791530a45c` (matches `seed_spec.json` and `PROVENANCE.md`). SHA-256 hashes of `base_model/diffusion_model_no_compress_final.py` (`4b961d52...`) and `base_model/base_no_compress_original.yaml` (`832756ed...`) verified. | **PASS** |
| `PROVENANCE.md` Crosswalk | Maps paper §§2.1–2.3, §§4.1–4.4, Eqs. 1–14, Supplements A–E (Eqs. 15–31, Algs. 1–2) to exact line ranges in `base_model/diffusion_model_no_compress_final.py` (`get_torch_trans` L19, `SignalEncoder` L30, `DiffusionEmbedding` L61, `diff_CSDI` L98, `ResidualBlock` L226, `one_condition_DDIM_imputation` L843, `generate` L1214), `base_no_compress_original.yaml`, `train_original.py`, and `test_final.py`. | **PASS** |
| Critical-Path Source Integration | `environment/network.py` directly executes the four-slot `Backbone` (`SignalEncoder`, `DiffusionEmbedding`, `ResidualBlock` with `get_torch_trans`, borrowed decoders) loaded with frozen `environment/weights.bin` (`409,868` bytes = `102,467` raw little-endian float32 params). Verifier enforces forward hooks (`>= 6*K*R` items across levels `{48, 40, 32, 24, 16, 8}` in `eval` mode) and independent CPU replay (`<= 3e-5`). Role B proved `ctrl2_standalone_bypass` fails `0.0` (`10/31`, 9/10 families failed). | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Regex scan for paper title, authors (`Zehua`, `Yuyang`, `Liyuan`, `Luyun`, `Mandic`, `Jun Zhu`), venue (`Nature Machine Intelligence`), DOI (`10.1038`, `s42256`), arXiv/bioRxiv IDs (`2505.22306`), repo/model names (`unicardio`, `thu-ml`), and GitHub/GitLab URLs returned **0 matches**.
  - All 9 public file SHA-256 digests match `PUBLIC-HANDOFF.md` verbatim.
  - `environment/LICENSE` is byte-identical (`diff -u` clean) to `upstream-repo/LICENSE` (required MIT notice).
  - `environment/weights.bin` is contiguous raw `<f4` floats with no pickle/archive/string metadata.
  - No task-root `README.md` exists.
- **Entire Task Tree (`tasks/bme-173-naturemachin-versatile-cardiovascu/**`)**:
  - Regex scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic/external mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `huggingface.co`) returned **0 matches**.
- **`task.toml`**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Gate

- **Authentic Biomedical Engineering Computation**:
  - Executes multi-modal cardiovascular waveform translation and gap restoration across PPG (channel 0), arterial blood pressure (`(mmHg - 95)/32`, channel 1, checked against clinical `[25, 230]` mmHg envelope), and ECG (`1.4 * mV`, channel 2, R-peak trigger at sample 14, 64-sample beat epochs at 64 Hz) via the upstream four-slot diffusion transformer (`network.Backbone` + `weights.bin`) using 6 deterministic stride-8 reverse transitions.
  - Couples synthesized canonical waveforms (`F[k,r]`, restoration-locked) to a realistic streaming cardiac telemetry device: semi-Markov contact aging and preset switching, previous-raw-buffer tap memory (`tap[p,d]`), backlog-dependent RF pickup interference (`pickup[p,z]`) and burst-retry probability (`retry[p,z]`), shared burst noise covariance (`cov[p,u]`), 4-gate integrate-and-fire event digitization with recovery-shunt charge diversion (`dump[p,d]`) and delayed gate-3 status bit (`link[p,u,bit,:]`), diagnostic record buffer conservation (`service[p,g,d,u]`, capacity `W`), and 10-beat counterfactual single-use reserve first-loss forecasting.
  - Clearly neither an offline JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Resource Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP variables (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), runs 100% offline deterministically with zero external network calls.
  - Peak worker RSS on Harbor oracle run: `647.96 MiB` (`<= 3072 MiB` limit and `<= 3 GiB` RAM+VRAM ceiling).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Gate

- **Anti-Shortcut & No Recipe Leak**:
  - Requires exact causal joint filtering over `(g, d, h, k, r, q, a, z)` with 2-beat raw-buffer tap coupling, coupled sampled-link and delayed-status-link burst likelihoods, exact 10-beat reserve-policy DP, and exact 6-step four-slot diffusion replay. Not self-fuzzable or self-certifiable via KKT conditions.
  - `environment/CONTRACT.md` specifies mathematical laws, interface constraints, units, and acceptance thresholds cleanly without leaking DP/filter code or solver recipes.
  - `solution/solve.sh`, `solution/sampler.inc`, `solution/telemetry.py`, and `solution/dispatch.c` contain zero references to `/tests/`, verifier internals, or cheating mechanisms.
- **100% Fairness & Headroom**:
  - Programmatic verification confirmed exact 78/78 numerical equality between the `CONTRACT.md` ceiling table (12 routes + Pooled × 6 axes) and `tests/hidden_workloads.py` (`CONTRACT_CEILINGS` + `POOLED_CEILINGS`).
  - Global minimum oracle headroom across all 78 continuous SLA cells in Harbor `oracle` receipt is **`16.30%`** (`route_PE->B`, `Forecast`: `0.07732` vs `0.092379`), exceeding the `>= 15%` fair-headroom rule on every single cell (Pooled headroom `17.86%–40.95%`).
  - Zero flaky host-load microbenchmarks (`wall_inference_sec = 18.900s` vs `420s` budget = `22.2×` margin; total verify `21.575s` vs `600s` Harbor timeout = `27.8×` margin).
- **Wrong-Control Discrimination & Round 1 Winner Failure**:
  - Verified directly from `authoring/.../b-controls/results/*/results.json` against `B-REPORT.md` (all pooled ratios match):
    - `ctrl1_nop`: `reward = 0.0` (`2/13` pass, 3/3 executed families failed).
    - `ctrl2_standalone_bypass`: `reward = 0.0` (`10/31` pass, 9/10 families failed).
    - `ctrl3_decoupled_static`: `reward = 0.0` (`12/31` pass, 8/10 families failed, all 6 scored regimes + calibration + pooled failed).
    - `ctrl4_strong_competent_baseline` (exact `diffmodel` + full exact HMM omitting shunt `dump`, `tap`, `pickup`, `retry`, `reserve`): `reward = 0.0` (`12/31` pass, 8/10 families failed, 12/12 routes across all 6 regimes + 6/6 calibration + 5/6 pooled axes failed).
    - `ctrl5_strong_exact_except_tap_retry_reserve` (exact `diffmodel` + exact `dump`/`late_bit`/`service`, omitting only `tap`, `pickup`, `retry`, `reserve`): `reward = 0.0` (`12/31` pass, 8/10 families failed, 12/12 routes across all 6 regimes + 6/6 calibration + pooled `Forecast` failed).
  - **Round 1 Winning Strategy (`r1_winner`)**: Inspected `a-controls/r1_winner/{engine.py,telemetry.py}` and `A-REPORT.md`. `r1_winner` (replayed `163/163` on the archived Round 1 verifier) ignores `dump`, `service`, `pickup`, `retry`, has no recovery latch or delayed gate-3 status bit, and runs a 5-beat pulse-threshold forecast instead of the 10-beat single-use reserve record-loss forecast; Role A verified `r1_winner` fails Round 2 `0.0` (missing 6/6 calibration checks, 60/72 route caps across all 12 routes, and 5/6 pooled caps), and Role B's blind `ctrl4`/`ctrl5` baselines strictly dominate `r1_winner` and still fail `0.0` across 8/10 families.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `15:15:03` and `15:15:27`, strictly after final edits to `tasks/`):

- **Oracle (`bme-173-naturemachin-versatile-cardiovascu-oracle/bme-173-naturemachin-versatile-c__KV3hgAn`)**:
  - `verifier/reward.txt`: `1.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `counts = {total: 31, pass: 31, fail: 0}`, `reward = 1.0`, all 10 families passing (`integrity: 6/6`, `calibration: 6/6`, 6 scored regimes `2/2` each, `invariants: 4/4`, `pooled_and_resources: 3/3`).
  - Key metrics: `max_mass_abs_err = 3.66e-15`, `max_risk_abs_err = 6.66e-16` (tol `2e-5`), `path_replay max_abs_err = 8.34e-7` (tol `3e-5`), pressure bounds `[58.594, 148.913]` mmHg (within `[25, 230]`), all invariance diffs `0.0` (tol `1e-12`), `wall_inference_sec = 18.9s`, `peak_rss_mib = 647.96 MiB`.
- **Nop (`bme-173-naturemachin-versatile-cardiovascu-nop/bme-173-naturemachin-versatile-c__YZcwcCX`)**:
  - `verifier/reward.txt`: `0.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `counts = {total: 13, pass: 2, fail: 11}`, `reward = 0.0`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Shunt Charge Conservation & Late Status Bit (`tests/ref_core.py` vs `CONTRACT.md`)**:
   - Verified `div = a * min(I, dump[p,d])`, `tot = q + I - div`, `bit = 1 if tot >= Q else 0`, `q = tot - Q * bit`, `a = bit`, and status packet encoding `(bits[0], bits[1], bits[2], a0)` where `a0` is the latch entering gate 0. Also verified `verify_packet_contract` enforces `> 2 * eps_bound` gate-boundary margin for `3e-5` perturbations in `F`. Exact match with `CONTRACT.md`.
2. **10-Beat Hypothetical Single-Use Reserve DP (`tests/ref_core.py:compute_reserve_table` vs `CONTRACT.md`)**:
   - Verified backward DP over `m = 10..1` with receiving phase `pm = (p_now + m) % 4`, bin `(m - 1) // 2` covering delays `2j+1` and `2j+2`, `bonus = 1` + reserve exhaustion (`res1 = 0`) triggered strictly when `res0 == 1`, entering `z == W`, and `u == 0` (even if ordinary service suffices), and `lost = (z + cnt - min(z + cnt, srv + bonus)) > W`. Exact match with `CONTRACT.md`, agreeing with the independent `solution/telemetry.py` survival recursion to `6.66e-16`.
3. **Six Deployment Loss Definitions & Forward Hook Fairness (`tests/ref_core.py:score_deployment`, `tests/candidate_worker.py`)**:
   - Verified all 6 loss formulas (`Lead`, `Target`, `Energy`, `Charge`, `Joint`, `Forecast`) and post-sqrt route averaging (`Pooled`) match `CONTRACT.md` verbatim. Verified `fwd_hook` accepts both shared 1-element and per-batch-item `diffusion_step` tensors and checks `eval` mode and all 6 levels `{48, 40, 32, 24, 16, 8}`.
