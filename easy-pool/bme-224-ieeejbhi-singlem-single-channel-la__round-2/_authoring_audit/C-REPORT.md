# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-224-ieeejbhi-singlem-single-channel-la`
- **Theme / Stack**: `T01_BSP` / `neuro-signal`
- **Verdict**: `ready_for_luna`
- **Score**: `96 / 100`
- **Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Seed & Publication Metadata** (`authoring/bme-224-ieeejbhi-singlem-single-channel-la/seed_spec.json`):
  - `pub_year`: `2026` (within `2025–2026`), venue `IEEE JBHI`, DOI `10.1109/jbhi.2026.3732223`.
- **Full-Text Artifacts**:
  - `paper.pdf`: Valid PDF document (version 1.7, 14 pages).
  - `paper.txt`: `86,150` bytes (`>= 14,000` chars).
- **Provenance Mapping** (`PROVENANCE.md`):
  - Concrete section/equation-to-file table mapping Paper Sections III.A–G, IV.A–E, V.A–D, VI.A–C to upstream files (`SingLEM/model.py`, `preprocessing/extract_features/adapters/singlem.py`, `preprocessing/build_trials/profiles/{profiles,transforms}.py`, `SingLEM/checkpoints/singlem_downstream_excluded.pt`).
- **Official Upstream Repository & Substantive Integration**:
  - `upstream-repo/` verified at exact `head_sha`: `6db5b5af95f12b6180ffa762723a71ef06c92a4b`.
  - Upstream checkpoint `SingLEM/checkpoints/singlem_downstream_excluded.pt` SHA-256 verified (`cb4c1b4f4a6fae99a984b883177e09b8c2fe44ed0d4c9a0ded3928dc425584bb`), exported cleanly as raw little-endian float32 `environment/weights.bin` (SHA-256 `12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c`).
  - Line-by-line `diff -u` of lines 1–322 of `upstream-repo/SingLEM/model.py` vs `environment/model.py` confirms exact architectural identity with only the single anonymized docstring change on line 280 (`"""Frozen EEG representation learning"""`).
  - Critical-path integration enforced via forward pre-hooks on `ad.model`, `ad.model.cnn`, `ad.model.TransformerEncoder`, and `EEGEncoder.receive` with anti-copy/anti-second-encoder guards (`02_standalone_bypass` scored `0.0`).
- **Status**: **PASS**

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Agent-Visible & Task-Tree Scan** (`tasks/bme-224-ieeejbhi-singlem-single-channel-la/`):
  - Exhaustive case-insensitive regex grep for paper title, model name, authors, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero leaks**.
  - `environment/LICENSE` retains only the required MIT organizational copyright notice (`Copyright (c) 2025 TTLAB at TUAT`) with zero paper/author/URL leaks.
  - `strings` scan on `environment/weights.bin` confirmed zero embedded metadata, pickle headers, checkpoint names, or provenance strings.
  - `task.toml` specifies `author_name = "BME-Bench"` and contains no `[verifier.environment]` block.
- **Status**: **PASS**

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**:
  - Couples real frozen CUDA single-channel EEG foundation encoder execution (`BandFeat` CNN + `SlidingWindow` + 4-layer `Embedding` Transformer + 12-layer `TransformerEncoder` + `DimRedLayer`) with unmarked cascaded digital EEG front-end acquisition fault recovery (quantized register offset runs + 4-page interleaved sample-lane complementary gain errors) and 164-sparse orthonormal DCT-II telemetry coding (`int16/128`, `|y| <= 100` µV) preserving waveform (`W`), 13–50 Hz band (`H`), 0–13 Hz band (`L`), 250 ms transient morphology (`T`), and worst-polarity (`±1`) neural representations across two 375 ms-staggered client grids (`R0`, `R48`).
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, preserves default `root` user, pins 2 CPU threads and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, copies only the 6 public workspace files, and executes 100% offline deterministically.
  - `environment/docker-compose.yaml` uses the authorized single-GPU NVIDIA reservation template.
  - Verified resource usage from Harbor oracle receipt: peak RSS `2.2625 GiB` (`<= 3.0 GiB`), peak CUDA reserved `1.4551 GiB` (`<= 2.0 GiB`), candidate subprocess `69.52 s` (`<= 480 s`), total verifier `76.88 s` (`<= 600 s`).
- **Status**: **PASS**

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Leakage & Non-Shortcut Design**:
  - `CONTRACT.md` specifies the exact observation model, interfaces, view/hook accounting, wire format, metric formulas, and all 42 acceptance thresholds without disclosing closed-form recovery or optimization recipes.
  - `solution/solve.sh`, `solution/views`, and `solution/codec` implement legitimate stopband FIR mirror-regressor lane-gain calibration, interval-likelihood offset recovery, dual-polarity Jacobian computation + rank-one inverse downdate spectral support selection, and Hessian-initialized batched BFGS refinement; zero `/tests/` access or cheating.
- **Fairness & Oracle Headroom**:
  - Every tested requirement and metric limit is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
  - Minimum oracle headroom across all 42 continuous SLAs is **`15.93%`** (`regime_fast_L`: `0.10178` vs limit `0.12106`), satisfying the `>= 15%` headroom rule on every scope and axis. Zero flaky timing/microbenchmark checks.
- **Wrong-Control Discrimination (Verified Against `b-controls/r2/` Logs)**:
  - All 7 Round 2 controls executed after the final `tests/workload.py` freeze and failed decisively (`reward = 0.0`):
    - `01_nop`: `0.0` (`1/6` passed).
    - `02_standalone_bypass`: `0.0` (`15/62` passed).
    - `03_decoupled_static`: `0.0` (`20/62` passed).
    - `04_r1_archived_winner`: `0.0` (`20/62` passed; confirms previous round's winning strategy fails cleanly).
    - `05_strong_competent_pos_only`: `0.0` (`24/62` passed).
    - `06_strong_competent_both_signs_adam`: `0.0` (`24/62` passed).
    - `07_ultra_strong_dp_both_signs_adam`: `0.0` (`34/62` passed; audited `workspace/adapter.py` and confirmed genuine 3-iteration robust stopband lane-gain + exact DP offset solver + 45-step LR-scheduled dual-polarity CUDA Adam still fails all 7 quality families).
- **Status**: **PASS**

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks

- **Verified Harbor Receipts** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`):
  - **Oracle** (`bme-224-ieeejbhi-singlem-single-channel-la-oracle/bme-224-ieeejbhi-singlem-single__Ay25Vx3`, executed after final task/test freeze):
    - `verifier/reward.txt`: `1.0`
    - `result.json`: `exception_info: null`
    - `verifier/results.json`: `62/62` passed (`0` failed) across all 11 families; `probe_forward_match` max tol ratio `0.13983`, `probe_vjp_match` max tol ratio `0.004012`, `perm_b4_order_invariance` max rel diff `0.000000`, `views_per_row = 392.0` (`in [2, 448]`), exact `cnn_tokens == 4 * views` and `tx_views == views` on all 5 `pack` calls.
  - **Nop** (`bme-224-ieeejbhi-singlem-single-channel-la-nop/bme-224-ieeejbhi-singlem-single__x9Q55Dx`, executed after final task/test freeze):
    - `verifier/reward.txt`: `0.0`
    - `result.json`: `exception_info: null`
    - `verifier/results.json`: `1/6` passed (`workspace_integrity` passed; `execution_hooks_and_resources` cleanly failed on `NotImplementedError`).
- **Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Immutable Prefix Boundaries**: Programmatically verified `model.py` first `12,357` bytes end immediately after `    def receive(self, x):\n` (SHA-256 `b899e93312ee139cd38937366e0d450bec83e3978dd98b5dde3582cafcc173a8`) and `adapter.py` first `2,737` bytes end immediately after `    def pack(self, x):\n` (SHA-256 `3cda0d4bf0d9fd3090f8082b66732564b9079a0d5e4b0ba34fa50bb268f7500f`).
  2. **Metric Formulas & 42 Acceptance Limits**: Verified exact implementation of `W`, `H` (`rfft` bins `48..181`, 13–50 Hz), `L` (`|F[0]|^2 + 2 * sum(|F[1..47]|^2)`), `T` (433 sliding 32-sample windows scaled by `464/32`), and worst-polarity `R0, R48` (`max(E(o,+1), E(o,-1))` in float64 before RMS aggregation), plus programmatic 42/42 exact match between `CONTRACT.md` table and `tests/verify.py` `LIMITS`.
  3. **Hidden Workload Compliance**: Verified `tests/workload.py` enforces all `CONTRACT.md` bounds (`|u| <= 100`, 0.5–50 Hz 4th-order zero-phase Butterworth + 0.035 µV RMS noise, `_verify_offset_contract`, `g[p]` in `{-2/16..2/16}`, 384 traces across 6 regimes × 2 conditions split 16+16 into two shuffled `B=192` batches, plus `B=1` edge and `B=4` permutation pair).

---

## Final Decision

All mandatory paper/repo grounding, anonymity, real-BME-systems authenticity, anti-shortcut fairness, baseline discrimination, and native Harbor 0.28.0 receipt checks pass with **0 defects** and **score = 96/100**. Approved as **`ready_for_luna`**.
