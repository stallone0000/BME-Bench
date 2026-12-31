# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-224-ieeejbhi-singlem-single-channel-la`

**Verdict**: `ready_for_luna`  
**Score**: `97 / 100`  
**Defects**: `0`  
**Task**: `bme-224-ieeejbhi-singlem-single-channel-la` (`T01_BSP`, `neuro-signal`, GPU)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Metadata (`seed_spec.json`)**: `"SingLEM: Single-Channel Large EEG Model"`, IEEE JBHI, `pub_year = 2026` (within 2025–2026), DOI `10.1109/jbhi.2026.3732223`.
- **Full-Text Paper on Disk**:
  - `authoring/bme-224-ieeejbhi-singlem-single-channel-la/paper.txt`: symlinked to prefetched full text (`86,150` bytes >= `14,000` chars; verified arXiv:2509.17920v3, 7 Sep 2026).
  - `authoring/bme-224-ieeejbhi-singlem-single-channel-la/paper.pdf`: valid PDF document, version 1.7 (14 pages).
- **Official Upstream Repo on Disk**:
  - `authoring/bme-224-ieeejbhi-singlem-single-channel-la/upstream-repo/`: verified git `HEAD = 6db5b5af95f12b6180ffa762723a71ef06c92a4b`, matching `seed_spec.json`.
  - Upstream checkpoint `SingLEM/checkpoints/singlem_downstream_excluded.pt` SHA-256 independently confirmed as `cb4c1b4f4a6fae99a984b883177e09b8c2fe44ed0d4c9a0ded3928dc425584bb`.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping of Paper Sections III.A–G and Equations (1)–(17) to upstream implementation files (`preprocessing/build_trials/profiles/{profiles,transforms}.py`, `preprocessing/extract_features/adapters/singlem.py`, `SingLEM/model.py`, `SingLEM/checkpoints/singlem_downstream_excluded.pt`).
- **Substantive Critical-Path Integration**:
  - Diff of lines 1–322 between `upstream-repo/SingLEM/model.py` and `environment/model.py` shows exact code fidelity with only a single docstring line anonymized (`"""SingLEM for EEG representation learning"""` → `"""Frozen EEG representation learning"""`).
  - `environment/adapter.py` adapts `upstream-repo/preprocessing/extract_features/adapters/singlem.py` (128 Hz, 0.01 µV scaling, 128-sample overlapping tokens at 96-sample stride, `mask_prob = 0.0`, frozen eval weights).
  - `environment/weights.bin` (`13,086,916` bytes = `3,271,729` little-endian `float32`s across 219 tensors, SHA-256 `12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c`) contains the exact numeric encoder weights without archive metadata or ASCII tags.
  - Standalone bypass control (`02_standalone_bypass`, top-164 DCT-II skipping `receive`) verified failing at `reward = 0.0` (`14/33` checks; `R0 = 20.260`, `R48 = 20.752` vs limit `0.154`, plus all hook checks failing).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Full-tree scan across `tasks/bme-224-ieeejbhi-singlem-single-channel-la/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed:
  - **Zero** paper title, author first/last names, venue, DOI, arXiv/bioRxiv ID, dataset names, or GitHub/GitLab/HTTP URLs.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** ASCII metadata tags inside `environment/weights.bin`.
  - Only the required MIT copyright line (`Copyright (c) 2025 TTLAB at TUAT`) appears in `environment/LICENSE`.
  - `task.toml` has `author_name = "BME-Bench"` and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Biomedical Engineering Computation**: Executes the real upstream frozen CUDA single-channel EEG foundation encoder (`BandFeat` 3/61/1 Conv1d + LayerNorm + ELU → `SlidingWindow` → 4-layer local `Embedding` Transformer → 12-layer global `TransformerEncoder` → `DimRedLayer`) on an offline rate-constrained single-electrode EEG telemetry problem (`<= 164` nonzero `int16` orthonormal DCT-II codes out of 464 samples at 128 Hz, decoded via fixed IDCT-II under a hard `|y| <= 100.0 µV` guard) requiring simultaneous preservation of full-band waveform energy (`W`), 13–50 Hz fast-band residual energy (`H`), and contextual EEG representations across two shifted receiver grids (`o=0` and `o=48`; `R0`, `R48`).
- **Container & Execution Constraints**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread env vars and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, runs 100% offline deterministically.
  - `environment/docker-compose.yaml` cleanly reserves 1 NVIDIA GPU (`capabilities: [gpu]`).
  - Verified resource footprint in Harbor oracle run: peak GPU reserved `840.0 MiB <= 2048.0 MiB`, peak process RSS `2244.66 MiB <= 3072.0 MiB` (`<= 3 GiB`), runtime `102.417 s` vs `600.0 s` (`5.86x` headroom).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Gate (PASS)
- **Non-Triviality & Zero Recipe Leakage**: `CONTRACT.md` specifies only the interfaces, wire format, distortion formulas, execution constraints, and acceptance thresholds without leaking any support-selection or optimization recipe. The problem is non-convex and combinatorial (`N=464, K=164` coupled through a 16-layer CNN-Transformer encoder on two shifted grids).
- **100% Fairness**: Every tested requirement (immutable file/prefix SHA-256s, determinism/thread/precision settings, forward & VJP probe tolerances, positional CUDA forward hooks, input non-mutation, batch-order independence, wire format `nnz <= 164` and `|y| <= 100.0 µV`, metric definitions `D, W, H, R0, R48`, and all pooled + 12-regime thresholds) is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
- **Oracle Cleanliness & Headroom**:
  - `solution/solve.sh`, `solution/views`, and `solution/codec` cleanly append implementations after `raise NotImplementedError` without touching `/tests/` or immutable prefixes.
  - Post-repair decoded amplitude guard in `solution/codec` uses the provable orthonormal $\ell_2$ rounding bound ($\sqrt{164}/256 \approx 0.050024$ µV) to enforce `|y| <= 100.0 µV` without increasing `nnz` or overflowing `int16` (`edge_4` peak `99.9497 <= 100.0 µV`).
  - Pooled oracle headroom: `W +27.33%`, `H +20.97%`, `R0 +26.42%`, `R48 +26.36%` (all `>= 20.97% >= 15%`).
  - Per-regime oracle headroom across all 12 hidden regimes: `+24.96%` to `+49.78%` (all `>= 15%`).
- **Baseline Discrimination (`b-controls/results/`)**: Independently verified `reward.txt == 0.0` across all 7 wrong controls on disk, including:
  - `01_nop`: `0.0` (`6/23`)
  - `02_standalone_bypass`: `0.0` (`14/33`)
  - `03_decoupled_single_client`: `0.0` (`20/33`, fails pooled + all 12 regimes)
  - `04_strong_competent_low95_adam` & `05_strong_competent_top164_adam`: `0.0` (`20/33`, fail pooled + all 12 regimes)
  - `06_fixed_low95_lbfgs`: `0.0` (`20/33`, fails pooled + all 12 regimes)
  - `07_fixed_low90_bfgs_clean` (250-step batched BFGS on fixed `low90+top74` support): `0.0` (`27/33`, fails pooled SLA `R0=0.1762, R48=0.1762` and 5 hidden regimes `R05, R06, R10, R11, R12` across 3 families).

---

## 5. Verified Native Harbor 0.28.0 Receipts & Hidden-Suite Spot-Checks (PASS)
- **Harbor `oracle` Receipt** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-224-ieeejbhi-singlem-single-channel-la-oracle/bme-224-ieeejbhi-singlem-single__NJuWjiq`):
  - Executed `2026-12-31 15:16:06–15:18:14 +0800` (strictly after `solution/codec` repair at `15:05:16 +0800`).
  - `verifier/reward.txt`: `1.0`; `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`.
  - `verifier/results.json`: `33/33` checks passed across all 9 families (`elapsed_sec: 102.417`, `pack_192_sec: 47.619`).
- **Harbor `nop` Receipt** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-224-ieeejbhi-singlem-single-channel-la-nop/bme-224-ieeejbhi-singlem-single__fjytEMP`):
  - Executed `2026-12-31 15:18:19–15:18:52 +0800`.
  - `verifier/reward.txt`: `0.0`; `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/results.json`: `6/23` passed, `17` failed cleanly on `NotImplementedError` (`elapsed_sec: 7.019`).
- **Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **13–50 Hz `rfft` band bins (`tests/grade.py:94`)**: At `N = 464`, `fs = 128 Hz`, `f[47] = 12.9655 Hz < 13`, `f[48] = 13.2414 Hz >= 13`, `f[181] = 49.9310 Hz <= 50`, `f[182] = 50.2069 Hz > 50`. Slice `fft_e[:, 48:182]` covers `k = 48..181` inclusive with factor `2.0 / d_denom`, matching `CONTRACT.md` exactly.
  2. **Two-grid tokenization (`tests/workloads.py:381-390` & `solution/views`)**: `o=0` spans `[(0,127),(96,223),(192,319),(288,415)]` and `o=48` spans `[(48,175),(144,271),(240,367),(336,463)]`, multiplied by float32 `0.01`, matching `CONTRACT.md` exactly; `probe_7_forward_match` error is `0.0` and `probe_7_vjp_match` max abs error is `1.86e-9` (vs tolerance `2e-5 + 1e-4 * |ref|`).
  3. **Immutable SHA-256 digests (`tests/grade.py:24-40`)**: All 4 immutable files (`LICENSE`, `CONTRACT.md`, `smoke.py`, `weights.bin`) and both immutable prefixes (`model.py` 12,357 bytes, `adapter.py` 2,737 bytes) independently recomputed and confirmed byte-for-byte identical.
  4. **Positional CUDA hooks & permutation check (`tests/candidate_exec.py:85-115`, `tests/grade.py:375-391`)**: Allows any valid batching of `(N, 4, 128)` positional CUDA calls totaling `>= 2*B` views, and checks permutation metric consistency with a generous `15%` relative bound (`oracle = 0.0`).

---

## Decision
All hard gates pass with zero defects and strong discrimination/headroom. Approved as `ready_for_luna`.
