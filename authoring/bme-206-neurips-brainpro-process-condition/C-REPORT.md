# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-206-neurips-brainpro-process-condition` (`T01_BSP`, stack `neuro-signal`, CPU ARM64)
- **Round**: 2
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026` (NeurIPS 2026; arXiv:2509.22050v4, 19 Nov 2026), repo `https://github.com/yi-ding-cs/brainpro`, pinned commit `776d73efa7718c2bd6675581dbcbb7f04870596d`.
- **Full-text artifacts on disk**:
  - `paper.txt`: **139,818 bytes** (`>= 14,000` chars), full text of *BrainPro: Process-conditioned Pretraining with Topographic Retrieval for Large EEG Models*.
  - `paper.pdf`: valid `PDF document, version 1.7`.
  - `upstream-repo/`: present on disk; `git rev-parse HEAD` confirmed exact match `776d73efa7718c2bd6675581dbcbb7f04870596d` with `script/models/BrainPro/BrainPro.py` and `script/channels.py`.
- **Provenance mapping (`PROVENANCE.md`)**: Concrete mapping from paper §§1–4, Figures 1–2, Equations (1)–(18), Algorithm 1, and Appendices A–S to pinned repo files, plus an exact line-level trim audit and explicit engineering-extension fit boundary.
- **Substantive critical-path code integration**:
  - `environment/spatial.py` embeds upstream `SpatialLearner` (`fine_grade_spatial_filters`, `coarse_grade_spatial_filters`, `coarse_grade_spatial_learning`, `fine_grade_spatial_learning`, `GELU + GroupNorm(4, K)`, `forward`) verbatim through `# Extension point` (verified SHA-256 `2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7`, length `3159`).
  - `environment/channels.py` embeds upstream 60-lead 10-10 `predefined_channels`, `parse_channel_number`, `build_channel_metadata`, `group_channels_by_name_and_parity`, `align_eeg`, and `channel_mask` (verified SHA-256 `fa1ab2b31d6fda4496e733632e91290d063cdc6c72f2ddad4816c6205f98d4d2`).
  - `environment/window.py` embeds upstream `MaskedWindow` and `brain_region_aware_reconstruction_loss` (verified SHA-256 `3b72dc67b3a3fd857bc3f15f296d755b98c4ccb8b046ba116d6df03f3caa07ca`).
  - `standalone_bypass` control fails `0.0` (fails 12/12 calibration basis checks and 12/12 regimes), confirming non-bypassable upstream integration.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Full regex scan across `tasks/bme-206-neurips-brainpro-process-condition/` checked paper title, all 9 author names, venue (`NeurIPS`), arXiv/bioRxiv/DOI IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`):
  - **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: **0 leaks**.
  - `environment/LICENSE-CBCR` matches `upstream-repo/LICENSE-CBCR` byte-for-byte (`diff` empty), properly preserving the required institutional license notice without leaking paper/author/repo provenance.
  - `task.toml` specifies `author_name = "BME-Bench"`, has no `[verifier.environment]`, and requests `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
  - Only hit in the entire task directory is the task ID string in the hidden `tests/verifier.py:4` module docstring (not agent-visible).

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic BME problem**: Causal real-time multi-channel scalp EEG inverse reconstruction under realistic wearable front-end physics — switched differential crossbar re-referencing on the buffered source clock, fractional sample delays and random-walk drift with unannounced resynchronization, continuous dual-tone pilot excitation, coupled direct cable strain and delayed contact rebound (`h[j+1] = 0.48 h[j] + m[j] + xi[j]`) overlapping protocol-specific scalp topographies, a live DC feedback servo continuing across lost packets, unflagged contact faults (exponential transients, attenuation, bridging), and upstream two-resolution coarse-to-fine topographic feature evaluation (`SpatialLearner.forward`).
- **Dockerfile & runtime envelope**: Uses authorized base image `bmebench-base-neuro-signal:arm64` (verified present locally), keeps default `root` user, pins 2-thread CPU execution (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`), runs 100% offline deterministically, and stays well within resource limits (`556.01 MiB` peak RSS vs `3072 MiB` budget; `58.86 s` wall time vs `580 s` guard / `600 s` Harbor timeout = `10.19×` margin).
- **Oracle hygiene**: `solution/solve.sh` + `solution/inverse.inc` appends a clean self-contained causal joint Gaussian/Cholesky smoother + pilot calibrator + robust fault-downweighting solver below `# Extension point`; zero access to `/tests/` or external data.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Non-shortcuttable & non-leaky**: `CONTRACT.md` defines the exact generative physics, interface, and acceptance criteria without revealing any closed-form solver architecture. Solving all six axes simultaneously requires joint state estimation over `(Z, r, b, h, m)` with cross-frame covariance propagation through both the DC servo and the `m[j] -> h[j+1]` mechanical coupling.
- **100% fairness & oracle headroom**: Every hard invariant (`<= 1e-10` adjoint, `<= 1e-9 µV` causal replay, `<= 1000 µV` range bound, read-only array preservation, frozen-file integrity), unit convention, and metric formula in `tests/verifier.py` is explicitly specified in `instruction.md` + `CONTRACT.md`. All 12 continuous SLA axes (6 pooled + 6 worst-regime) show **`15.44% – 24.82%`** oracle headroom (`>= 15%` everywhere).
- **Verified wrong-control discrimination (6/6 failed `0.0`)**:
  - `nop`: `0.0` (`7/40`, `NotImplementedError`).
  - `standalone_bypass`: `0.0` (`7/40`, fails all 12 calibration checks and 12 regimes).
  - `decoupled_naive`: `0.0` (`22/40`, fails all 12 regimes & 6 pooled SLAs).
  - `strong_competent_baseline`: `0.0` (`22/40`, multi-stage DCT-II pilot + resync + Huber IRLS + crossbar + 180-dim smoother without joint `(Z,r,b,h,m)` covariance; fails all 12 regimes across F3–F6).
  - `r1_winner` (Round 1 winning `gpt-6.2-sol` trial `PscQb69`): `0.0` (`22/40`, fails all 12 regimes across F3–F6).
  - `fullcov_uncoupled_rebound` (near-oracle ablation decoupling only `m[j] -> h[j+1]`): `0.0` (`27/40`, 240 sessions run; fails **12/12 regimes** across all 4 regime families F3–F6 and pooled `Rebound = 2.070 > 1.58`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Inspected directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-206-neurips-brainpro-process-condition-oracle/bme-206-neurips-brainpro-process__Q4UAR55`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `reward_valid = true`, `task_checksum = 5177db2202ae86aa226eedd8abb4ff1bf89c668621d6a67f01260d06785ef73b`
  - `verifier/results.json`: `40/40` checks passed across all 8 families, `240/240` sessions, `0` early-stopped regimes, `peak_rss_mib = 556.01`, `elapsed_sec = 58.86`
  - Pooled RMSEs vs ceilings: `Combined 1.82469 <= 2.28 (20.0%)`, `Slow 0.77596 <= 0.92 (15.7%)`, `Rebound 1.33599 <= 1.58 (15.4%)`, `Increment 0.67146 <= 0.865 (22.4%)`, `Features 0.13344 <= 0.158 (15.5%)`, `Seam 0.61903 <= 0.795 (22.1%)`.
- **Nop** (`bme-206-neurips-brainpro-process-condition-nop/bme-206-neurips-brainpro-process__BuUFjcu`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `exception_info = null`, `reward_valid = true`, identical `task_checksum`
  - `verifier/results.json`: `7/40` passed (`33` failed), `elapsed_sec = 6.99`, `peak_rss_mib = 523.7`.
- **Receipt freshness**: All files under `tasks/bme-206-neurips-brainpro-process-condition/` have mtimes strictly preceding the Harbor oracle/nop trial completions, and `tests/test.sh` and `tests/verifier.py` SHA-256 hashes match `B-REPORT.md` verbatim.

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md`

1. **Adjoint linear operator basis check (`FrozenSpatialRef.exact_adjoint`, `verifier.py:137-144`)**: Probes `fine_linear` and `coarse_linear` on `torch.eye(C)` before activation and returns `(f_lin + c_lin).T`, ensuring `fields.T @ v` equals the sum of both pre-activation 8-vectors over the retained montage regardless of packet visibility or midline `region_idx == 0` leads. Exact match to `CONTRACT.md` §Calibration.
2. **Buffered crossbar, continuous pilot, fractional delay & DC feedback (`simulate_session`, `verifier.py:424-460`)**: Applies the current frame's `(neg, fraction)` across the 22-sample window `s = 20j-2 .. 20j+19` (zero prehistory for `Y` and `r` at `t=-2,-1`, continuous pre-startup `PILOT_EXT` for `p[s]`), computes `l = min(1, floor(d)), f = d - l`, applies `g` to delayed `U_j` plus undelayed `b` and `L @ m[j] * exp(-n/8)`, and advances `b[c, j+1]` using the undelayed pre-pilot mean of `W_j[:, 2:22]` on all lanes including dropped packets. Exact match to `CONTRACT.md` §Mechanical pickup and DC feedback.
3. **Six per-session losses (`compute_session_losses`, `verifier.py:512-559`)**: Verified `Combined` (`w = 0.5 + sigmoid(8*(m - 0.5))` matching `window.py` with `T=8.0`), `Slow` (25 nonoverlapping 80-sample bins squared after branch averaging), `Rebound` (centered `q` projection of `D_hat - D` over all `C x 100` frames), `Increment` (`E[:, 1:] - E[:, :-1]`), `Features` (`Y/100` through frozen `SpatialLearner.forward` with `GroupNorm(4, 8)` normalizing each of the 6 batch items independently), and `Seam` (`E[:, 20::20] - E[:, 19:1980:20]` across the exact 99 frame boundaries `j = 1..99`). Exact match to `CONTRACT.md` §Acceptance.
