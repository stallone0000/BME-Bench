# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-173-naturemachin-versatile-cardiovascu` (Round 1)

- **Verdict**: `ready_for_luna`
- **Score**: `97 / 100`
- **Defects**: `0`
- **Subdomain / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (*Nature Machine Intelligence*, DOI `10.1038/s42256-025-01147-y`, arXiv `2505.22306`), official repo `https://github.com/thu-ml/unicardio`, `head_sha = 980e63bbdadae7335dd44faa4cccd0791530a45c`.
- **On-Disk Full-Text & PDF Verification**:
  - `authoring/bme-173-naturemachin-versatile-cardiovascu/paper.txt`: exists (symlink to prefetched), **123,826 chars** (`>= 14,000`), SHA-256 `e7f98fc732d2042519ffb547908f7e4a19097fbbbe6e7a1fb4f5dfac5051c78b` matches `PROVENANCE.md`.
  - `authoring/bme-173-naturemachin-versatile-cardiovascu/paper.pdf`: exists (symlink to prefetched), valid PDF 1.5 (`3,511,222` bytes, 49 pages), SHA-256 `6af440e441a85494460046c043ce74cdd162a0f66445cc1537cd6dd412d3bfb1` matches `PROVENANCE.md`.
- **Upstream Repo & Crosswalk Verification**:
  - `authoring/bme-173-naturemachin-versatile-cardiovascu/upstream-repo/`: exists (symlink), `git rev-parse HEAD` = `980e63bbdadae7335dd44faa4cccd0791530a45c` (exact match).
  - `PROVENANCE.md` maps Paper §§2.1–2.3, 4.1–4.4, Eqs. 1–14, Suppl. A–E (Eqs. 15–31, Algs. 1–2) to `base_model/diffusion_model_no_compress_final.py` (SHA-256 `4b961d52...` verified) and `base_model/base_no_compress_original.yaml` (SHA-256 `832756ed...` verified), plus documents the Round 1 streaming device extension cleanly.
- **Substantive Critical-Path Integration**:
  - `environment/network.py` directly integrates the upstream 4-slot cardiovascular diffusion transformer (`SignalEncoder`, `DiffusionEmbedding`, `Backbone` with `input_projection_modality_1..4`, `output_projection1..3`, `borrow_mode` decoder inheritance, and `ResidualBlock` with `get_torch_trans`, gated sigmoid/tanh activation, and residual/skip aggregation).
  - `environment/engine.py` initializes the 50-step quadratic diffusion schedule and loads frozen `weights.bin` (little-endian float32, no pickle/archive metadata).
  - Role B's `ctrl2_standalone_bypass` (skipping `diffmodel`) fails `0.0` (`47/163` passed, failing F1 forward-hook `6*K*R` eval check, F2 replay across all 19 banks, F3, F5, F6, and F7).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Public File Integrity**: All 9 public files (`instruction.md`, `task.toml`, and `environment/*`) match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.
- **Provenance Leak Scan** (`instruction.md`, `task.toml`, `environment/**` including binary `weights.bin`, `solution/**`, `tests/**`):
  - **0 leaks** of paper title, individual author names, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URL, Dropbox URL, or upstream/dataset identifiers (`UniCardio`, `thu-ml`, `MIMIC`, `WESAD`, `CSDI`, `DDIM`).
  - *Audited note*: `environment/LICENSE` preserves the verbatim MIT notice (`Copyright (c) 2025 TSAIL group`) required when shipping `network.py`, with zero paper title, author names, venue, DOI, arXiv ID, or repository URL.
- **Infrastructure & Mirror Leak Scan** (entire `tasks/bme-173-naturemachin-versatile-cardiovascu/`):
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Container & Runtime (`environment/Dockerfile`)**:
  - Uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins single-threaded numerical env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and executes 100% offline deterministically on CPU.
  - Harbor `oracle` resource usage: peak RSS **`746.43 MiB`** (`<= 3072 MiB`, **4.1×** margin); cumulative inference **`34.453s`** (`<= 420.0s`, **12.2×** margin); total verifier wall time **`53.036s`** (`<= 600.0s`, **11.3×** margin).
- **Biomedical Engineering Authenticity**:
  - Genuine multi-modality cardiovascular signal synthesis and causal streaming telemetry across 64 Hz PPG, arterial blood pressure (`(mmHg - 95)/32`), and ECG (`1.4 * mV`) windows.
  - Couples 6-step noise-conserving conditional diffusion synthesis (12 cross-modality translation and missing-segment restoration routes with `[25, 230]` mmHg arterial pressure bounds) to a two-link streaming cardiac telemetry receiver featuring semi-Markov contact aging, contact-triggered preset switching, previous-raw-buffer tap memory, shared correlated burst noise across sampled and event links, charge-conserving integrate-and-fire pulse digitization, and 5-beat first-passage heavy-traffic risk forecasting.
  - Not a JSONL puzzle and not a black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Gate (PASS)

- **Non-Leakage & Solution Integrity**:
  - `CONTRACT.md` defines all physical laws, tensor conventions, invariants, and 78 ceilings cleanly without leaking closed-form filter or DP code.
  - `solution/solve.sh`, `solution/sampler.inc`, and `solution/telemetry.py` were inspected in full: clean exact causal Bayesian filter + 5-step DP forecaster + 6-step `diffmodel` generator; zero cheating or `/tests/` access.
  - OS process-boundary pipe (`tests/grade.py` -> isolated `/tmp` copy of `tests/worker.py`, `/tests` stripped from `sys.path`) enforces strict one-frame-at-a-time causality.
- **Fairness & Oracle Headroom**:
  - Programmatic AST verification confirmed **0 mismatches** across all **78 ceilings** (12 routes × 6 axes + 6 Pooled) between `environment/CONTRACT.md` and `tests/reference.py`.
  - Minimum oracle headroom across all 78 continuous SLAs in the native Harbor `oracle` run is **`16.53%`** (`BE->P_Charge`: `0.060552 <= 0.072541`), with next lowest `16.84%` (`B->E_Lead`) and Pooled binding headrooms `20.82%` (`Target`) and `23.78%` (`Charge`) — all comfortably `>= 15%`.
- **Wrong-Control & Round-0 Winner Discrimination**:
  - Verified directly in `authoring/.../b-controls/out_ctrl*/results.json`:
    - `ctrl1_nop`: **0.0** (`3/4` passed, fails `NotImplementedError` on `generate`).
    - `ctrl2_standalone_bypass`: **0.0** (`47/163`, fails **6/7** families: F1, F2, F3, F5, F6, F7).
    - `ctrl3_decoupled_naive`: **0.0** (`87/163`, fails **4/7** families: F3, F5, F6, F7).
    - `ctrl4_strong_competent_baseline` (exact `diffmodel` + full `(g,d,h,k,r,q)` HMM omitting `tap`, shared burst coupling, and 5-step DP): **0.0** (`110/163`, fails **4/7** families & 5/6 pooled axes).
    - `ctrl5_strong_single_flaw_notap` (100% exact on every equation including shared burst `u`, event link, and exact 5-step DP, omitting *only* previous-raw-buffer `tap`): **0.0** (`119/163`, fails **4/7** families & 4/6 pooled axes).
  - Round 0 winning strategy (`a-controls/r0_winner`): structurally incompatible with Round 1's causal `start`/`step` streaming, contact-triggered preset switching, event link, and 5-beat traffic risk forecast; furthermore, even wrapped in an upgraded adapter granting exact `(r, q | k)` and exact oracle `risk` (`a-controls/r0_winner/adapter.py`), Role A proved it fails **`0.0`** across 11/12 routes and 4/6 pooled axes (`A-REPORT.md`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Verified directly from Role B's native Harbor 0.28.0 output artifacts (zero post-Harbor source modifications confirmed via timestamps):

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-173-naturemachin-versatile-cardiovascu-oracle/bme-173-naturemachin-versatile-c__GjXZX7D`):
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: **`163 / 163` passed** (`0` failed) across all 7 families (`F1: 43/43`, `F2: 25/25`, `F3: 7/7`, `F4: 8/8`, `F5: 36/36`, `F6: 36/36`, `F7: 8/8`); max path replay error `6.26e-7 <= 3e-5`; max exact calibration error `1.11e-15 <= 2e-5`; all 6 pressure streams inside `[60.13, 154.19]` mmHg (`subset of [25, 230]`); `infer_sec = 34.453s`, `peak_rss_mib = 746.43 MiB`, `total_verifier_sec = 53.036s`.
- **Nop** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-173-naturemachin-versatile-cardiovascu-nop/bme-173-naturemachin-versatile-c__3eENG8j`):
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: `3 / 4` passed (`1` failed with `NotImplementedError` on untouched `Engine.generate`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **4-Slot Diffusion Mask, Gap Fill, Noise Conservation & Lock (`tests/reference.py:92-151` vs `CONTRACT.md`)**:
   - `ReferenceDiffModel.build_mask` allows each query to attend to its own 64-sample slot and all available condition slots (`0.0`), blocking all other pairs (`-inf`). `replay` sets gap samples of an available target to `-2.5` only in the network input, uses `mode = 3` (restoration) or `mode = target` (translation) with `borrow_mode = target`, steps across levels `(48, 40, 32, 24, 16, 8) -> (40, 32, 24, 16, 8, 0)` with exact noise conservation, and `lock_bank` overwrites `~gap` samples in `F` only without altering returned `paths`. Exact match with `CONTRACT.md`.
2. **Event-Link Charge Conservation, Quantization Margin & 5-Step Risk DP (`tests/reference.py:175-248` vs `CONTRACT.md`)**:
   - `compute_event_tables` implements `min(Q-1, floor(sensitivity[p,d] * |sum_n gates[p,j,n] F[k,r,n]|))` and exact carry `q_in + deposit = Q * bit + q_out`, verified invariant under `±3e-5` perturbations to `F` via `verify_deposit_margin` on every stream. `compute_risk_table` evaluates first-high-traffic arrival over `t+1..t+5` excluding the current frame with phase increment `(pt+1)%4`, matching the oracle's independent implementation to `1.11e-15`.
3. **Deployment Loss Definitions & Normalization (`tests/reference.py:553-613`, `tests/grade.py:103-122` vs `CONTRACT.md`)**:
   - `score_deployment` computes float64 Lead RMS (including zero fills), Target RMS against clean held-out `Y_clean`, Energy proper score over `(k,r)` pairs with RMS distance `d(a,b)` on `F`, Charge CRPS over `j=0..Q-2`, Joint clipped negative log-likelihood (`max(1e-12, w)`), and Forecast RMSE (`sqrt(mean_i sum_{j=0..5} (risk_i[j] - L_i[j])^2)`). Exact match with `CONTRACT.md`.

---

## 7. Final Verdict

All mandatory audit gates pass with zero defects, authentic upstream cardiovascular diffusion transformer integration, strict anonymity, verified native Harbor 0.28.0 `oracle=1.0` and `nop=0.0` receipts, `>= 16.53%` fair oracle headroom across all 78 ceilings, and decisive failure (`0.0`) of 5 Role B controls (including single-flaw `notap`) plus the Round 0 winning strategy.

**Approved: `ready_for_luna` (`score: 97`).**
