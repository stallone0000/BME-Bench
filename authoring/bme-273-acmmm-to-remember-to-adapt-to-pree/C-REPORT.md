# Role C Independent Engineering, Real-Systems & Anonymity Audit · Round 1

- **Task ID**: `bme-273-acmmm-to-remember-to-adapt-to-pree`
- **Theme / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100** (0 real defects)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| Publication year | **PASS** | `seed_spec.json`: `pub_year = 2025`, ACM MM 2025, DOI `10.1145/3746027.3754751`. |
| Full-text paper on disk | **PASS** | `authoring/.../paper.txt` = **80,655 bytes** (`>= 14,000` chars); `paper.pdf` resolves to a valid `PDF document, version 1.7, 11 page(s)`. |
| Official upstream repo & SHA | **PASS** | `authoring/.../upstream-repo/` resolves cleanly with `git rev-parse HEAD` = `80835faaae88f963380118ad43021fa1c93c20f1` (exact match to `seed_spec.json`). |
| `PROVENANCE.md` mapping | **PASS** | Maps paper §§3.1–3.5, Eqs. 1–13, App. A/D, Algorithm 1, and §§4.1–4.5 directly to upstream `trainer.py` (`RppgEstimatorTrainer.continue_tta`), `utils/util.py` (`cal_psd_hr`), `losses/CELoss.py`, and `archs/ResNet3D.py`. |
| Critical-path source integration | **PASS** | `environment/trainer.py` (`RppgEstimatorTrainer.continue_tta`) and `environment/utils/util.py` (`cal_psd_hr`, `single_psd_hr`) substantively embed the upstream continual TTA loop (spatial crop pseudo-labeling, uncertainty-driven Fisher-matrix selective freezing, gradient-cosine modulation with conflict rejection, student/teacher EMA) and 40–179 bpm Hanning PSD estimator. Role B proved `ctrl2_standalone_bypass = 0.0` via exact non-editable source checks and parent-side `RefTrainer` execution. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Automated grep across `tasks/bme-273-acmmm-to-remember-to-adapt-to-pree/`**: Zero hits for paper title, authors (`Shuyang`, `Jingang`, `Guoying`), venue (`ACM MM`, `ACMMM`), DOI (`10.1145`), arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo/handle names (`physrap`, `xjtucsy`), upstream datasets (`VIPL-HR`, `UBFC`, `BUAA-MIHR`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **SHA-256 Handoff Parity**: All 8/8 distributed files in `tasks/.../` match `authoring/.../PUBLIC-HANDOFF.md` byte-for-byte.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, CPU-only (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation**: Unlabeled continual calibration of a contactless facial rPPG optical sensor (`300 × 10 × 3` float64 optical-density clips across 8 cyclic skin ROIs + 2 nonperfused reference surfaces at 30 fps) under non-stationary scene-wide illumination and tracking drift, multi-setup abrupt returns, persistent (2–4 spikes after visit 1) vs transient (12–20 spikes) local edge-crossing tracking disturbances, isotropic preview tile errors, correlated heterogeneous RGB detector noise, and residual-update preemption inside the immutable upstream continual TTA engine. Not an offline JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, executes 100% offline deterministically on CPU, and stays well within memory budget (`1040.66 MiB <= 3072 MiB` combined evaluator + worker peak RSS).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Anti-Shortcut**: Worker subprocess (`tests/worker.py`) never sees latent factors (`p`, `a`, `L`, `M`, `E`, `D`), measurement traces, regime IDs, or scores; independent parent-side `RefTrainer` prevents monkey-patching; non-editable regions of `trainer.py` and `utils/util.py` are verified byte-exact after universal newline normalization; `A -> B -> A` probe streams enforce reset isolation and `<= 1e-12` replay determinism.
- **No Solution Leakage**: `environment/CONTRACT.md` specifies the physical signal family, interfaces, immutable residual update math, and scoring definitions without revealing the reference solution recipe (cross-region factor-model repair, persistent 2–4 spike landmark recall, DCT tail noise covariance bank, ridge-masked subspace pooling, `29/k` EIV DOF gain debiasing, and `-0.8 * student` preemption).
- **Solution Integrity**: Audited `solution/solve.sh`, `solution/features.py`, and `solution/update.py` — clean causal signal-processing implementation patching only `# BEGIN EDIT` / `# END EDIT` blocks; zero reads of `/tests/` or cheating.
- **Discrimination Controls (Round 1)**: Role B's `b-controls/controls_summary.json` and `B-REPORT.md` verify 6/6 wrong controls fail `reward = 0.0` on full 24 streams/regime (3,456 scored pairs):
  - `ctrl1_nop`: `0.0` (`2/3`)
  - `ctrl2_standalone_bypass`: `0.0` (`1/2`)
  - `ctrl3_memoryless_decoupled`: `0.0` (`4/70`, fails clinical guard, all 12 regimes, and all 5 pooled SLAs)
  - `ctrl4_strong_competent_r1`: `0.0` (`43/70`, passes Light & Noise, fails 27 checks across all 12 regimes + pooled SLA on Gain `0.01050 > 0.0102`, Motion `0.76419 > 0.077`, Spectrum `0.23544 > 0.0297`)
  - `ctrl5_r0_winner` (archived Round 0 `gpt-6.2-sol medium` winning strategy): `0.0` (`17/70`, fails clinical guard, all 12 regimes, and 4/5 pooled SLAs)
  - `ctrl6_r0_oracle` (archived Round 0 oracle): `0.0` (`17/70`, fails clinical guard, all 12 regimes, and 4/5 pooled SLAs)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Redundant Re-Run)

Verified existing Role B native Harbor 0.28.0 receipts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-273-acmmm-to-remember-to-adapt-to-pree-oracle`)**:
  - Trial `bme-273-acmmm-to-remember-to-ada__kQXT5Ya`, `task_checksum = 7454a7ee1bd48b01db3d9c95caa0bed83297ef9d9a120acf8da32515b3b639fa`, finished `2026-12-31T18:37:54` (after latest task edit `18:28:04`).
  - `verifier/reward.txt` = `1.0`, `result.json` `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **`70 / 70` passed**, `3,456` scored pairs across 12 hidden regimes, `0` clinical gain guard violations (`min_gain = 0.9299`, `max_gain = 1.1104` inside `[0.2, 1.8]`), `probe_replay_max_diff = 0.0`, `total_rss_mib = 1040.66 MiB <= 3072 MiB`, `elapsed_sec = 51.726 s` (**11.6×** timeout headroom vs `600 s`).
  - Continuous SLA headroom: **>= 21.62%** across all 65 continuous checks (tightest: `pooled:light = 0.064271 <= 0.082` at **21.62%** headroom; tightest per-regime: `R09_band_edge_low_hr:light = 0.078316 <= 0.103` at **23.96%** headroom).
- **NOP (`bme-273-acmmm-to-remember-to-adapt-to-pree-nop`)**:
  - Trial `bme-273-acmmm-to-remember-to-ada__HtavkaG`, identical `task_checksum`, finished `2026-12-31T18:38:30`.
  - `verifier/reward.txt` = `0.0`, `result.json` `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `2 / 3` passed (both source integrity checks pass; unimplemented `observations` raises `NotImplementedError` cleanly in `2.157 s`).

---

## 6. Independent Ground-Truth Spot-Checks (PASS)

Executed an independent read-only verification script inside `bmebench-base-neuro-signal:arm64` checking `tests/evaluator.py` and `tests/phantom.py` directly against `environment/CONTRACT.md`, `environment/trainer.py`, and `environment/utils/util.py`:

1. **Fixed TTA Engine & Spectral PSD Bit-Exactness**: `RefTrainer.continue_tta` vs `environment/trainer.py` (`RppgEstimatorTrainer.continue_tta`) produced `0.0` max abs diff over 4 sequential steps; `ref_single_psd_hr` vs `environment/utils/util.py` (`single_psd_hr`) produced `0.0` max abs diff; `np.hanning(300)` matches `(1 - cos(2πn/299))/2` to `4.44e-16`.
2. **All 10 Thresholds & `gain_adj` Formula**: All 5 pooled ceilings and 5 regime ceilings in `CONTRACT.md` match `evaluator.py` exactly (`10/10`); verified `gain_adj == gain + 2 * noise / sqrt(300)` across all 12 regimes in `results.json` to `< 1e-15`, while pooled `gain` uses unadjusted `mean(|g - 1|)` exactly as specified.
3. **Hidden Phantom Physical Invariants**: Sampled 24 independent streams (2 per regime × 12 regimes) from `tests/phantom.py` and confirmed `cal_video` shape `(300, 10, 3)` float64 centered `< 1e-11`, `a >= 0` with `a[8:, :] == 0` and mean skin green `== 1.0`, `p_meas` zero-mean unit-RMS (`< 1e-12`), centered `L_meas`/`M_meas`/`E_meas`, and `4 <= n_local_patches <= 7` with persistent vs fresh excursion counts matching `CONTRACT.md`.

---

## 7. Final Decision

All mandatory iron-law, anonymity, authenticity, anti-shortcut, fairness, Round 1 discrimination, and Harbor receipt gates pass with **0 defects** and **96 / 100** quality score. Approved as **`ready_for_luna`**.
