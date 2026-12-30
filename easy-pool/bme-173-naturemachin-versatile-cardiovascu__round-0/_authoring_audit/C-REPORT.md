# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-173-naturemachin-versatile-cardiovascu`

- **Verdict**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: `0`
- **Subdomain / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (*Nature Machine Intelligence*, DOI `10.1038/s42256-025-01147-y`, arXiv `2505.22306`), repo `https://github.com/thu-ml/unicardio`, `head_sha = 980e63bbdadae7335dd44faa4cccd0791530a45c`.
- **On-Disk Full-Text & PDF Verification**:
  - `authoring/bme-173-naturemachin-versatile-cardiovascu/paper.txt`: exists (symlink to prefetched), **125,113 bytes** (`>= 14,000` chars), SHA-256 `e7f98fc732d2042519ffb547908f7e4a19097fbbbe6e7a1fb4f5dfac5051c78b` matches `PROVENANCE.md`.
  - `authoring/bme-173-naturemachin-versatile-cardiovascu/paper.pdf`: exists (symlink to prefetched), valid PDF 1.5 (49 pages), SHA-256 `6af440e441a85494460046c043ce74cdd162a0f66445cc1537cd6dd412d3bfb1` matches `PROVENANCE.md`.
- **Upstream Repo & Crosswalk Verification**:
  - `authoring/bme-173-naturemachin-versatile-cardiovascu/upstream-repo/`: exists, `git rev-parse HEAD` = `980e63bbdadae7335dd44faa4cccd0791530a45c` (exact match).
  - `PROVENANCE.md` provides a concrete line-level crosswalk mapping Paper §§2.1–2.3, 4.1–4.4, Eqs. 1–14, Suppl. A–E (Eqs. 15–31, Algs. 1–2) to `base_model/diffusion_model_no_compress_final.py` (SHA-256 verified), `base_no_compress_original.yaml` (SHA-256 verified), `self_process.py`, `train_original.py`, and `test_final.py`.
- **Critical Execution Path Integration**:
  - `environment/network.py` directly embeds the upstream four-slot cardiovascular diffusion transformer (`Backbone`, multi-scale 6-kernel `SignalEncoder`, `DiffusionEmbedding`, `ResidualBlock` with `get_torch_trans`, `forward_time`, `time_embedding`, gated sigmoid/tanh activation, residual/skip sum, and `borrow_mode` auxiliary slot decoder inheritance).
  - `environment/engine.py` loads the 50-step quadratic noise schedule and frozen `weights.bin` (409,868 bytes, raw little-endian float32, no pickle/archive metadata).
  - Role B's `ctrl2_standalone_bypass` (linear-interpolation bypass ignoring `diffmodel`) failed `0.0` (`20/53`, failing all 8 hidden families including `antibypass_diffmodel_usage` hook and all 12 DDIM replays).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Public File Integrity**: All 9 public files (`instruction.md`, `task.toml`, and `environment/*`) match `PUBLIC-HANDOFF.md` SHA-256 checksums verbatim.
- **Provenance Leak Scan (`instruction.md`, `task.toml`, `environment/**` + `strings weights.bin`)**:
  - **0 leaks** of paper title, individual author names, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URL, Dropbox URL, or dataset names (`MIMIC`, `WESAD`, `UniCardio`, `CSDI`).
  - *Audited note*: `environment/LICENSE` preserves the verbatim upstream MIT license notice (`Copyright (c) 2025 TSAIL group`), as legally required by MIT when shipping `network.py`; it contains no paper title, individual author names, venue, DOI, arXiv ID, or repository URL.
- **Infrastructure & Mirror Leak Scan (entire `tasks/bme-173-naturemachin-versatile-cardiovascu/` tree)**:
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Container & Runtime (`environment/Dockerfile`)**:
  - Base image: `bmebench-base-neuro-signal:arm64` (authorized ARM64 stack).
  - Keeps default `root` user, enforces single-threaded numerical libraries (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), runs 100% offline deterministically on CPU.
  - Peak RSS in Harbor `oracle` run: `716.05 MiB` (`< 3072 MiB` budget); 12-deployment candidate runtime `14.050s` (`<= 420s`); total verifier wall time `39.172s` (`<= 600s`, 15.3× margin).
- **Biomedical Engineering Authenticity**:
  - Genuine coupled physiological telemetry & conditional waveform synthesis problem across synchronized 64 Hz PPG, arterial blood pressure (ABP, `(mmHg - 95)/32`), and ECG (`1.4 * mV`) windows.
  - Combines episode-fixed unknown sensor presets (`prior`, `gain`, `delay`), phase-indexed morphology Markov dynamics (`cardio`), non-Markovian dwell-time contact dropout (`entry`, `hazard`, `change`), raw-buffer 2-beat carryover (`tap`), aperture averaging (`index`), and correlated multi-lead burst noise (`burstprob`, `cov`) with deterministic 6-step DDIM conditional generation across all 12 translation and gap-restoration routes, clinically bounded arterial pressure (`[25, 230]` mmHg), and strictly proper Energy scoring.
  - Not a JSONL stdin/stdout puzzle and not a black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Gate (PASS)

- **Anti-Shortcut & Non-Leakage**:
  - `CONTRACT.md` specifies the physical acquisition law, network slot/mask/noise-conservation specification, and exact scoring formulas without leaking the factored forward-backward algorithm or DDIM implementation.
  - `solution/solve.sh`, `solution/sampler.inc`, and `solution/telemetry.py` were inspected in full: zero cheating, zero `/tests/` access, clean implementation of exact semi-Markov forward-backward smoothing and 6-step DDIM sampling through `self.diffmodel`.
- **Fairness & Oracle Headroom**:
  - Verified via AST comparison that all 65 numeric limits (12 routes × 5 axes + 5 Pooled limits) in `tests/workloads.py` match `environment/CONTRACT.md` verbatim.
  - Minimum oracle headroom across all 65 continuous limits in the native Harbor `oracle` run is **15.87%** (`PE->B` Energy), with every route's binding headroom in `15.9%–23.5%` and Pooled binding headroom at **28.9%** (`>= 15%` required).
- **Wrong-Control Discrimination (Verified in `b-controls/logs/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`2/4` passed, fails `engine_construct_and_generate_api`).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`20/53` passed, fails **8/8** families).
  - `ctrl3_decoupled_static`: `reward = 0.0` (`35/53` passed, fails **6/8** families).
  - `ctrl4_strong_causal_filter` (exact DDIM + exact forward filter physics, no backward pass): `reward = 0.0` (`47/53` passed, fails **4/8** families).
  - `ctrl5_strong_notap_smoother` (exact DDIM + full forward-backward smoother omitting raw-buffer `tap`): `reward = 0.0` (`42/53` passed, fails **6/8** families).
  - `ctrl6_strong_map_hard` (exact DDIM + full forward-backward smoother with hard MAP decoding): `reward = 0.0` (`43/53` passed, fails **5/8** families).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (zero post-Harbor edits confirmed via file timestamps):

- **Oracle (`bme-173-naturemachin-versatile-cardiovascu-oracle/bme-173-naturemachin-versatile-c__jTYfpY7`)**:
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: `53 / 53` passed (`0` failed) across all 8 hidden families; max DDIM replay error `5.662e-07 <= 3e-5`; `candidate_12dep_sec = 14.05`, `total_verifier_sec = 39.172`, `peak_rss_mib = 716.05`.
- **Nop (`bme-173-naturemachin-versatile-cardiovascu-nop/bme-173-naturemachin-versatile-c__pqrHBKJ`)**:
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: `2 / 4` passed (`NotImplementedError` on untouched `Engine.generate`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **4-Slot Attention Mask, Gap Fill, & Auxiliary Slot (`tests/workloads.py:109-145` vs `CONTRACT.md`)**:
   - `build_mask(avail)` blocks all query-key pairs (`True` in PyTorch boolean `attn_mask`) except each query's own 64-sample slot and all `avail` condition slots (`False`). `_base_tensor` replaces `target` gap indices with `-2.5` only during restoration (`target in channels`), sets `mode = 3` for restoration and `mode = target` for translation, and sets `borrow_mode = target`. Exact match with `CONTRACT.md` and `network.py`.
2. **Zero-Padded Delay, Raw-Buffer Tap Carryover, & Phase Aperture (`tests/workloads.py:173-244` vs `CONTRACT.md`)**:
   - `compute_raw_apertures` implements positive delay shifting features later (`raw[n] = gain * atlas[n - delay]`, zero outside `[0, 63]`) and computes the 2-sample arithmetic mean at `index[p, c, j]` and `index[p, c, j] + 1`. `simulate_episodes` uses `R_ap[g, 0, d_cur, k_cur]` at `t = 0` and blends `tap[p, d_cur] * R_ap[g, p, d_prev, k_prev] + (1 - tap[p, d_cur]) * R_ap[g, p, d_cur, k_cur]` for `t > 0` at receiving phase `p = t % 4`. Exact match with `CONTRACT.md`.
3. **Restoration Sample Lock, Clinical Pressure Bounds, & Energy Score (`tests/workloads.py:678-711`, `tests/grade.py:274-281` vs `CONTRACT.md`)**:
   - For restoration (`target in channels`), `F[:, :, ~gap]` is locked to the target atlas channel prior to clinical pressure decoding `32.0 * F_locked + 95.0` (`[25.0, 230.0]` mmHg check across all `target == 1` deployments; oracle observed range `[57.9, 138.9]` mmHg). Energy score computes `mean_i [ sum_k w_ik d(k, z_i) - 0.5 sum_k sum_j w_ik w_ij d(k, j) ]` in float64 with `d(k, j) = RMS(F[k] - F[j])` over probes and samples. Exact match with `CONTRACT.md`.

---

## 7. Final Decision

All mandatory audit gates pass with zero defects, authentic upstream cardiovascular diffusion transformer integration, strict anonymity, verified native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts, >=15.87% fair oracle headroom across all 65 SLA axes, and verified failure (`0.0`) of 6 wrong controls including 3 strong competent baselines across 4–8 hidden families.

**Approved: `ready_for_luna` (`score: 96`).**
