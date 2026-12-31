# Role C Independent Engineering, Real-Systems & Anonymity Audit Report — `bme-273-acmmm-to-remember-to-adapt-to-pree`

## Verdict: `ready_for_luna` | Score: `96 / 100`

All mandatory hard-reject gates (2025–2026 full-text paper + official repo grounding, Day-1 anonymity and zero infra/provenance leaks, Real-BME-Systems authenticity, fairness & anti-shortcut discrimination, and native Harbor 0.28.0 receipt verification) **PASS** with **zero defects**.

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)

- **Metadata (`seed_spec.json`)**:
  - Title: *To Remember, To Adapt, To Preempt: A Stable Continual Test-Time Adaptation Framework for Remote Physiological Measurement in Dynamic Domain Shifts*
  - Venue / Year: ACM MM **2025** (`pub_year = 2025`, DOI `10.1145/3746027.3754751`, arXiv `2510.01282`)
  - Official Repo: `https://github.com/xjtucsy/physrap` at `head_sha = 80835faaae88f963380118ad43021fa1c93c20f1`
- **On-Disk Verification**:
  - `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/paper.pdf`: Valid 14-page PDF (`3,557,919` bytes; `pdfinfo` confirms exact title, authors, and Oct 2025 arXiv PDF).
  - `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/paper.txt`: Exists on disk, **`80,655` chars** (`>= 14,000` char minimum).
  - `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/upstream-repo/`: Exists on disk (`10` `.py` files including `trainer.py` and `utils/util.py`), `git rev-parse HEAD` independently verified as exact `80835faaae88f963380118ad43021fa1c93c20f1`.
  - `PROVENANCE.md`: Explicitly maps Paper Sections/Equations/Algorithms (§§3.1–3.5, Eqs. 1–14, App. A–D, Algorithm 1) to exact upstream repo files/line ranges (`trainer.py` L317–550, `utils/util.py` L73–112, `losses/CELoss.py`), and transparently documents CPU optical-head adaptations.
- **Critical-Path Upstream Integration**:
  - `environment/trainer.py` retains the real continual TTA loop (`RppgEstimatorTrainer.continue_tta`: 8 cyclic spatial-crop augmentations, teacher/student temporal & spectral confidence/uncertainty, Fisher information matrix diagonal + off-diagonal related-group protection/freezing, soft PSD cross-entropy pseudo-label loss, current-vs-future gradient cosine alignment & conflict rejection, and teacher EMA `alpha = 0.90`).
  - `environment/utils/util.py` retains `single_psd_hr` (adapted from upstream `cal_psd_hr` L73–112 for CPU float32 + `1e-12` floor) and batched `cal_psd_hr`.
  - Independent AST verification confirms exact AST equivalence of `continue_tta` between `environment/trainer.py` and `tests/verify.py` (`ImmutableRppgTrainer`), exact SHA-256 verification of non-editable prefix/suffix blocks in `utils/util.py` and `trainer.py`, and proven non-bypassability (`ctrl2_standalone_bypass = 0.0`, `ctrl5_strong_no_preempt = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance/Infra Leak Audit (PASS)

- **Full-Task Directory Grep (`tasks/bme-273-acmmm-to-remember-to-adapt-to-pree/`)**:
  - Zero hits for paper title, author names (`Shuyang`, `Jingang`, `Xu Cheng`, `Haoyu Chen`, `Xin Liu`, `Jian Xu`, `Guoying`), venue (`ACM MM`, `acm.org`), DOI (`10.1145/...`), arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo/method names (`physrap`, `xjtucsy`), or paper datasets (`VIPL-HR`, `UBFC`, `BUAA`).
  - Zero hits for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope.cn`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]`.
- **Clean File Layout**:
  - Only expected files exist under `environment/`, `solution/`, `tests/`, `instruction.md`, and `task.toml` (no leftover caches, logs, or control scripts). Both `tests/test.sh` and `solution/solve.sh` have executable permissions (`-rwxrwxr-x`).

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Domain Computation**: Authentic contactless optical rPPG multi-ROI small-signal absorbance calibration (8 cyclic facial skin patches + 2 nonperfused camera reference surfaces, 3 RGB channels, 300 frames at 30 fps) under mixed illumination (brightness + chromatic), bursty spatially varying tracking motion, anisotropic heteroscedastic sensor noise, abrupt camera setup switches, dormant-source revisits, and continuous transfer drift—directly coupled with the upstream continual TTA residual head (`continue_tta`). Not a stdin/stdout JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default `root` user, installs no external network dependencies, runs 100% offline deterministically on CPU, and stays well within memory budget (`1675.41 MiB <= 3072 MiB` combined parent + worker peak RSS).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No Algorithm Leakage / No Self-Fuzzability**:
  - `CONTRACT.md` specifies only the physical signal model, exact interfaces, scoring equations, and execution/memory/determinism limits; it does NOT leak the reference solution's factor analysis, multi-setup fingerprinting, DCT-II GEVD beamformer, pulse-harmonic notching, or `-0.8 * student` preemption.
  - `solution/solve.sh` cleanly injects `solution/features.py` and `solution/update.py` into the `# BEGIN EDIT` / `# END EDIT` blocks without reading `/tests/` or tampering with the harness.
- **Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Spectral Distance (`single_psd_hr`)**: Verified `CONTRACT.md`'s Hann-windowed direct DFT projection (`b = 40..179 bpm`, `2πbn/1800`, `1e-12` floor, float32 computation, float64 conversion before `0.5 * L1`) matches `tests/verify.py` (`single_psd_hr` + `L330–L332`) and `environment/utils/util.py` identically.
  2. **Per-Regime Adjusted Gain vs Pooled Gain**: Verified `CONTRACT.md`'s rule (`mean(|g - 1|) + 2 * mean(sd(Ev)) / sqrt(300) <= 0.069` per regime; unadjusted `mean(|g - 1|) <= 0.0112` pooled across the 12 regime means) matches `tests/verify.py` (`L522–L568`) and `tests/phantom.py` (`POOLED_CEILINGS`, `REGIME_CEILINGS`) exactly.
  3. **Physical Generative Invariants (`tests/phantom.py`)**: Verified `p` is zero-mean unit-RMS (`sd(p)=1`, 40–160 bpm with respiratory AM & harmonics), `a` has zero reference entries and mean green skin sensitivity `1.0`, and every new camera setup exposes all four disturbance sources for at least its first two clips (`seen >= 2` guard on all dormancy/revisit branches `L402–L422`), matching `CONTRACT.md` strictly.
- **Fair Oracle Headroom & Wrong-Control Discrimination**:
  - Independently recomputed from Harbor `oracle` `verifier/results.json`: all **10** continuous ceilings sit strictly inside **`15.81%–21.51%`** headroom (`pooled_gain` `16.93%`, `pooled_light` `20.18%`, `pooled_motion` `21.08%`, `pooled_noise` `18.91%`, `pooled_spectrum` `18.58%`, `maxreg_gain_adj` `15.81%`, `maxreg_light` `20.87%`, `maxreg_motion` `21.51%`, `maxreg_noise` `17.88%`, `maxreg_spectrum` `19.85%`), with `0 / 2,304` per-pair gain-guard violations and zero host-load timing assertions.
  - Verified on-disk B-control receipts in `authoring/.../b-controls/results/*.json`: all **7** controls (`ctrl1_nop`, `ctrl2_standalone_bypass`, `ctrl3_decoupled_stateless`, `ctrl4_strong_ewma`, `ctrl5_strong_no_preempt`, `ctrl6_strong_unweighted`, `blind_positive_ref`) score **`0.0`** across `>= 3` hidden families (`heteroscedastic_noise`, `optical_chromatic_shift`, `pooled_sla`, plus `multi_setup_revisit` and `combined_coupled_stress` on EWMA/stateless baselines).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (matching `task_checksum = 0901a33a206e4c9218b8733f838b8ca1dd518a0d7c42fc1d57a5adcecf93de84`, with all task file mtimes strictly predating the Harbor runs):

| Trial | `reward.txt` | `exception_info` | Cases Passed | `elapsed_sec` | Peak RSS |
|---|---:|---|---:|---:|---:|
| `bme-273-acmmm-to-remember-to-adapt-to-pree-oracle` (`__R7Jfjj8`) | **`1.0`** | `null` | **22 / 22** (all 12 regimes + 5 pooled + integrity + determinism + memory) | `35.706 s` (vs `600 s`) | `1675.41 MiB` (`<= 3072 MiB`) |
| `bme-273-acmmm-to-remember-to-adapt-to-pree-nop` (`__y2Ti9v9`) | **`0.0`** | `null` | **4 / 22** (18 failed) | `4.357 s` | `1626.92 MiB` |

No Harbor re-run required; receipts are complete, consistent, and current.

---

## Summary Decision

- **Status**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: None (`[]`)
