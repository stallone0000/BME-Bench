# Role C Independent Engineering, Real-Systems & Anonymity Audit Report — `bme-197-npjdigitalme-actitect-a-generaliza`

- **Task ID**: `bme-197-npjdigitalme-actitect-a-generaliza`
- **Theme / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100** (0 defects)

---

## 1. Iron-Law Full-Text Paper & Official Repo Grounding Audit — **PASS**

| Check | Evidence | Status |
| --- | --- | :---: |
| Publication year ∈ `{2025, 2026}` | `seed_spec.json`: `pub_year = 2026` (*npj Digital Medicine*, DOI `10.1038/s41746-026-02738-8`, arXiv `2511.05221`) | **PASS** |
| Full-text `paper.pdf` exists & valid | `authoring/.../paper.pdf` (12,505,095 bytes, valid PDF 1.7, 37 pages via `pdfinfo`, title/authors match `seed_spec.json`, SHA-256 `ef37261f05197a7d313b33e0c0eb4e60c9920376a130dffb8381754fadad26cd`) | **PASS** |
| Full-text `paper.txt` ≥ 14,000 chars | `authoring/.../paper.txt` (117,889 bytes, SHA-256 `79d28aecd98b991637b2cb720a3f91c62368d9fa400eccfa19804e3c6ffccd05`) | **PASS** |
| `PROVENANCE.md` section-to-code traceability | Maps Paper §§1, 2.1, 2.2, 2.7, 4.1–4.3, Figs. 1a–b, 2a–d, Eq. (1), Tables S2/S5 directly to pinned upstream files (`P/processing/resampling.py`, `P/processing/calibration.py`, `P/processing/filter.py`, `P/processing/movements.py`, `P/features/local_.py`, `P/utils/data_utils.py`) | **PASS** |
| `upstream-repo/` pinned `head_sha` | `git -C upstream-repo rev-parse HEAD` == `a088d8e97ac324c40755c8c28fa7a7227664c7f5` (exact match to `seed_spec.json` and `PROVENANCE.md`) | **PASS** |
| Substantive upstream source-code integration on critical path | Verified diffs between `upstream-repo/libs/actitect/src/actitect/` and `environment/wrist/` (`filter.py`, `movements.py`, `local_.py`, `utils.py`, `calibration.py`, `resampling.py`). `tests/verify_suite.py` enforces exact SHA-256 digests on all 6 protected files before import and executes exclusively via `wrist.pipeline.process` / `analyse` / `intensities`. Role B proved `standalone-bypass == 0.0` (0/1). | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

Scanned every file under `tasks/bme-197-npjdigitalme-actitect-a-generaliza/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):

- **Zero paper/author/venue/ID/URL leaks**: 0 matches for paper title, `ActiTect`, `rbdisco`, `REM sleep behavior`, authors (`Bertram`, `Ophey`, `Röttgen`, `Bozek`, `Sommerauer`, etc.), `npj Digital Medicine`, DOI (`10.1038`, `s41746`), arXiv (`2511.05221`), bioRxiv, GitHub/GitLab URLs, or emails.
- **Zero environment/infrastructure/mirror leaks**: 0 matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **License file hygiene**: `environment/LICENSE` preserves the generic PolyForm Noncommercial License 1.0.0 text verbatim with zero author/org/repo identifiers.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Workspace hygiene**: No stray files, no `__pycache__`, no wrong-control scripts inside `tasks/`; `tests/test.sh` and `solution/solve.sh` are executable (`-rwxr-xr-x` / `-rwxrwxr-x`).

---

## 3. Real-BME-Systems Authenticity Audit — **PASS**

- **Dockerfile**: Uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 2-thread BLAS/OMP/MKL/Torch env vars and `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically.
- **Authentic BME Signal Processing**: Solves genuine wearable nocturnal actigraphy engineering challenges grounded in the upstream pipeline:
  1. Blind triaxial accelerometer calibration (`wrist/calibration.py`) for symmetric positive-definite cross-axis gain matrix `A`, bias `b`, and linear thermal drift `k*(T-30)` from contaminated unordered 10 s stationary summaries.
  2. Multi-sensor irregular-clock / multi-sample-gap / single-axis-impulse restoration and 16-tap (150 ms) causal gravity-coupled bed-vibration cancellation with smoothly drifting scalar contact strength (`wrist/resampling.py`).
  3. Downstream evaluation through unmodified upstream zero-phase 4th-order 0.8–20 Hz Butterworth bandpass (`wrist/filter.py`), nocturnal movement bout grouping (`wrist/movements.py`), and local RMS magnitude extraction (`wrist/local_.py`).
- **Resource Envelope**: Verifier + worker combined peak RSS is `1043.49 MiB <= 3072 MiB` (<= 3 GiB RAM, 0 GPU); oracle verify time is `22.166 s` (`27.0×` margin under `600 s` Harbor timeout).

---

## 4. Anti-Shortcut, Fairness & Contract Alignment Spot-Checks — **PASS**

- **No algorithm leakage or oracle cheating**: `CONTRACT.md` specifies only the physical forward model, interfaces, and scoring rules (explicitly stating no prescribed estimator rules). `solution/solve.sh` cleanly patches `calibration.py` (`sphere.py`) and `resampling.py` (`recover.py`), never accesses `/tests/`, and uses no hardcoded case seeds.
- **Ground-truth spot-checks (`tests/verify_suite.py` & `tests/regimes.py` vs `environment/CONTRACT.md`)**:
  1. *Calibration invariants* (`verify_suite.py:103-136` vs `CONTRACT.md:17-19,50-51`): Exact match on symmetry `max |L - L^T| <= 1e-8`, `eigvalsh(L, UPLO="L") in [0.75, 1.25]`, and 12 signed Cartesian unit-vector probes at `23 °C` and `37 °C` (`<= 4 mg`). Generator draws `A` eigenvalues in `[0.858, 1.142]`, `|b| <= 0.096`, `|k| <= 0.0094`, `T in [20, 40] °C`, `M in [200, 800]`.
  2. *Bout & waveform scoring formulas* (`verify_suite.py:139-174` vs `CONTRACT.md:31-47`): Exact match on `D = 1000*(F(X)-F(Y))`, Quiet (`~mx`), Active (`mx`), Detail (`mx[1:] & mx[:-1]`), Energy (`1000*mean(|R(X,I)-R(Y,I)|)` on reference spans via `wrist.pipeline.intensities`), Extent (`100*sum(mx!=my)/sum(mx)`), pre-filter checks (`max ||Y|| <= 4.0 g`, `mean ||X-Y|| <= 0.010 g`), and exact pooled/regime `<=` limits with no rounding.
  3. *Causal bed model, off-grid sampling & determinism* (`regimes.py:840-995`, `verify_suite.py:306-318` vs `CONTRACT.md:10,24-26`): Exact match on causal zero-prehistory FIR lags `0..15` (`<= 150 ms`), `[1, u(t)]` strap+gravity coupling scaled by smooth `s(t)`, not-a-knot `CubicSpline` off-grid sampling at exact `[0, (P-1)/100]` endpoints, 1/4096 g ADC quantization clipped to `±8 g`, and post-suite Case 0 re-run determinism (`<= 1e-12`; oracle achieves `0.0` for both `C` and `Y`).
- **Oracle headroom (`>= 15%` required on all continuous metrics)**:
  - Pooled headroom: Quiet **+20.79%** (`1.9644 / 2.48`), Active **+20.08%** (`4.7953 / 6.00`), Detail **+21.50%** (`2.5511 / 3.25`), Energy **+21.33%** (`0.3697 / 0.47`), Extent **+27.60%** (`0.3113 / 0.43`).
  - Worst-regime headroom: Quiet **+27.51%**, Active **+18.64%**, Detail **+17.79%**, Energy **+22.71%**, Extent **+27.71%**.
- **Wrong-control discrimination**: Role B verified 6/6 independent wrong controls fail `0.0` (`nop`, `standalone_bypass`, `decoupled_naive`, `strong_competent_baseline`, `strong_gravity_baseline`, and `full_gravity_classical`), with even the near-complete classical gravity-coupled IRLS baseline failing 12/12 regimes and 3/5 pooled SLAs.

---

## 5. Verified Native Harbor 0.28.0 Receipts (Fresh & Consistent)

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `16:12:32` and `16:13:01`, strictly after the final task edits at `16:07:13`):

- **Oracle** (`bme-197-npjdigitalme-actitect-a-generaliza-oracle/bme-197-npjdigitalme-actitect-a__DBagzw9`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`69/69` passed**, 0 failed across all 7 families (`integrity_and_interface` 2/2, `calibration_physical_invariants` 24/24, `reconstruction_physical_invariants` 24/24, `determinism_and_statelessness` 1/1, `regime_slas` 12/12, `pooled_slas` 5/5, `resource_budget` 1/1), `wall_sec: 22.166`, `total_rss_mib: 1043.49`, `n_recordings: 24`.
- **Nop** (`bme-197-npjdigitalme-actitect-a-generaliza-nop/bme-197-npjdigitalme-actitect-a__PP5QVpH`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`0/1` passed** (`aborted: integrity_failed`).

---

## 6. Final Decision

All iron-law paper/repo grounding, anonymity, real-BME-systems authenticity, anti-shortcut, fairness/headroom, and native Harbor 0.28.0 receipt checks pass with **0 defects**. Approved as **`ready_for_luna`** (score **96/100**).
