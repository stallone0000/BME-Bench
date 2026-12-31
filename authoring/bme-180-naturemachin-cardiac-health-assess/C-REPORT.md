# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-180-naturemachin-cardiac-health-assess` (Round 2)

**Verdict**: **`ready_for_luna`** | **Score**: **98 / 100** | **Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Grounding (PASS)

- **Seed Specification** ([seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-180-naturemachin-cardiac-health-assess/seed_spec.json)): `pub_year = 2026` (*Nature Machine Intelligence*, DOI `10.1038/s42256-026-01180-5`; arXiv:2507.01045v1, June 2025), official repository `https://github.com/guxiao0822/cardiac-sensing-fm`, `head_sha = a699d8909541a4ac1a629bebd5e13148df70b60b`.
- **On-Disk Full-Text Artifacts**:
  - [paper.pdf](file:///data/shared/benchmarks/bme-bench/authoring/bme-180-naturemachin-cardiac-health-assess/paper.pdf): Valid 15-page PDF 1.7 (`3,898,852` bytes, verified via `pdfinfo`).
  - [paper.txt](file:///data/shared/benchmarks/bme-bench/authoring/bme-180-naturemachin-cardiac-health-assess/paper.txt): `61,199` characters (`>= 14,000` required).
- **Provenance Mapping** ([PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-180-naturemachin-cardiac-health-assess/PROVENANCE.md)): Maps paper sections/figures/tables (Figs 1–2, 3c, 4, 6–8; Tables 1–3) to exact upstream code paths (`network/model.py`, `utils/preprocess.py`, `utils/extract_ecg_feature.py`, `utils/extract_ppg_feature.py`), explicitly distinguishing upstream mechanisms from synthetic benchmark extensions with zero fabricated equations or clinical claims.
- **Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` exists on disk at exact verified `HEAD = a699d8909541a4ac1a629bebd5e13148df70b60b`.
  - [backbone.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/environment/network/backbone.py) directly integrates upstream `FeedForward`, `Attention` (with pair-masked `softmax(QK^T / sqrt(d))V`), `Transformer`, and the signal path (`Encoder`) of `CSFM`.
  - [model.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/environment/network/model.py) retains upstream `ChannelWiseLinear` verbatim (LF line endings) as the immutable superclass and live readout of `DenseHead`; the first 35 lines (through `wearable = super().forward(...)`) are SHA-256 locked by `tests/grade.py`.
  - [receiver.npy](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/environment/network/receiver.npy): Verified flat `<f4` NumPy array of `56,149` finite float32 values (`allow_pickle=False`), clean 128-byte header, zero embedded strings/metadata.
  - Critical-path dependence proven by `ctrl2_standalone_bypass` failing `0.0` specifically on `intervention_zero_readout_projection_dependence` (`max_diff=0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Deep Scan Across All Task Files** (`tasks/bme-180-naturemachin-cardiac-health-assess/**`):
  - Zero occurrences of paper title, author names (`Xiao Gu`, `David Clifton`, etc.), venue (`Nature Machine Intelligence`), DOI, arXiv/bioRxiv/medRxiv IDs, `CSFM`, or GitHub/GitLab/HTTP(S) URLs.
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Task Configuration** ([task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/task.toml)): `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 1200.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Authentic Biomedical Engineering Computation**: Streaming causal beat-by-beat 12-lead ECG reconstruction from 2 rotated/mixed wearable electrical channels + peripheral PPG encoded via the frozen upstream multi-channel patch Transformer receiver (`network/backbone.py` + `receiver.npy` + `ChannelWiseLinear`). Solvers must jointly resolve unannounced strap reorientation and gain jumps, abrupt conduction pattern switches, lagged exertion/recovery hysteresis, piecewise-linear cardiac clock warps (`D, S, Q, P`), coupled repolarization/vascular transient episodes (`a, d, w, r`), post-mixing single-channel contact plateau artifacts, localized motion transients, random packet erasures, 4 two-beat total electrical outages, and exact Einthoven/Goldberger physical limb conservation laws (`<= 1e-5 mV`). Not a stdin/stdout JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Runtime** ([Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/environment/Dockerfile)): Authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins single-threaded BLAS/OpenMP/MKL, 100% offline and deterministic, peak combined RSS `1238.91 MiB <= 3072 MiB`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No Shortcut / No Recipe Leak**: Problem is a genuine non-stationary streaming multimodal inverse problem (not self-fuzzable or self-certifiable convex KKT). [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/environment/CONTRACT.md) fully specifies all acquisition distributions, interpolation formulas, physical invariants, metric formulas, and all 66 inclusive float64 ceilings without leaking any closed-form solver algorithm.
- **Oracle Cleanliness** ([solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/solution/solve.sh), [estimator.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/solution/estimator.py)): Preserves lines 1–35 of `network/model.py` byte-for-byte, consumes `wearable` from `super().forward(...)`, strictly causal with per-instance state, never reads `/tests/` or cheats, never mutates inputs.
- **Fair Oracle Headroom**: Across all 66 continuous SLAs in the Harbor oracle receipt, headroom spans **`+15.62%`** (`II + V2:QuietST`, `18.66` vs `22.12 µV`) to **`+41.59%`** (`I + II:Excursion`, `21.41` vs `36.66 µV`), with **0 cells below 15%**. Runtime is **`162.97 s`** (`7.36×` below 1200 s Harbor timeout, `7.18×` below 1170 s internal budget), zero flaky host-load microbenchmarks.
- **Wrong-Control Discrimination (Verified in `b-controls-r2/`)**:
  - `nop` (Harbor): **0.0** (`5/6`, raises `NotImplementedError`).
  - `ctrl2_standalone_bypass`: **0.0** (`14/81`, fails `intervention_zero_readout_projection_dependence` with `max_diff=0.0` + all 66 SLAs).
  - `ctrl3_decoupled_static`: **0.0** (`15/81`, fails all 66 SLAs across all 4 regime families).
  - `ctrl4_strong_competent` (inspected source — genuine bug-free causal Huber tracker with `ids` unscrambling, AR(1) prior, jump reset, ridge `(a, d, w)`, and exact limb conservation): **0.0** (`15/81`, fails all 66 SLAs across all 4 regime families).
  - `ctrl5_r1winner` (archived Round-1 winning strategy): **0.0** (`26/81`, passes `QuietST` only; fails 55/66 SLAs across `Wave`, `Excursion`, `ActiveST`, `Late`, `Outage` in all 4 regime families).

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts & Hidden-Suite Spot-Checks (PASS)

### Native Harbor 0.28.0 Receipts
- **Oracle** (`bme-180-naturemachin-cardiac-health-assess-oracle/bme-180-naturemachin-cardiac-hea__GcwWAVg`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info = null`, `verifier_result = {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `81 / 81` passed across all 9 hidden families (`elapsed_sec = 162.968`, `parent_peak_rss_mib = 518.89`, `worker_peak_rss_mib = 720.02`, `total_peak_rss_mib = 1238.91`, `stdout_clean = true`).
  - Receipt timestamp (`15:41:53`) is strictly newer than all files under `tasks/bme-180-naturemachin-cardiac-health-assess/` (`<= 15:38:56`).
- **NOP** (`bme-180-naturemachin-cardiac-health-assess-nop/bme-180-naturemachin-cardiac-hea__QYzYcL7`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info = null`, `verifier_result = {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `5 / 6` passed, cleanly caught `DenseHead.forward raised NotImplementedError()`, timestamp `15:42:18`.

### Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Interpolation, Warp & Hysteresis** ([sim.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/tests/sim.py)): Verified Catmull-Rom cubic formula, linear effort interpolation over `-1 + k/4`, piecewise-linear knot map `u = [0, 36, 50-20S, 90+20S, 126+Q, 199+Q] -> v = [0, 36, 50, 90, 126, 199]` clamped outside range, and effort-recovery blend `b = clip((v-90)/12, 0, 1)` with `h_n = 0.8 h_{n-1} + 0.2 e_n` match `CONTRACT.md` exactly.
2. **Transient Repolarization/Vascular Coupling & Post-Mixing Contact Offset** ([sim.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/tests/sim.py)): Verified `U, V, W` RMS normalization from `cal[0, 4, :12, {70, 144, 76}]`, uniform signed active run lengths (`6..10`, total 16) and positive 3-part quiet partitions of 16, optical reflection terms `c1, c2, c3, tau, r`, ascending-ID electrical mixing with arbitrary `ids` permutation, post-mixing single-channel contact offset `C L(j, l, l+q)` (`p=0.32`), and packet erasure rules (4 two-beat outage bursts, optical patches 3–6 preserved).
3. **Isolation, Integrity & 66 Float64 Ceilings** ([grade.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/tests/grade.py), [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess/tests/worker.py)): Programmatically verified all 4 immutable SHA-256 digests (`__init__.py`, `backbone.py`, `receiver.npy`, first 35 lines of `model.py`) and all 66 `CEILINGS` values match `CONTRACT.md` identically; verified `worker.py` redirects `fd 1` before importing candidate code, enforces `strict=True` state loading, CPU/dtype/shape/finiteness, and bit-for-bit input non-mutation on every beat.

---

## 6. Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, anti-shortcut, baseline-discrimination, and Harbor 0.28.0 receipt checks pass with **0 defects**. Approved as **`ready_for_luna`** with score **98 / 100**.
