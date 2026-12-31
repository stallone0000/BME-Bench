# Role C Final Gate Adjudication Report — `bme-308-miccai-ducx-decomposing-unfairness`

- **Task ID**: `bme-308-miccai-ducx-decomposing-unfairness`
- **Subdomain / Stack**: `T11_BHI` / `neuro-signal` (`gpu_required = false`)
- **Final Status**: **`finalized`**
- **Gate Mode / Round**: `sol62_medium_x1` (round `0`)
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`**
- **Score**: **97 / 100**
- **Verified UTC**: `2026-12-31T12:11:16Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`, 0/1)

- **Trial Directory**: `synth/harbor-jobs/bme-sol-bme-308-miccai-ducx-deco-r0-a1-1798718180/bme-308-miccai-ducx-decomposing__uW7uCtT`
- **Checksum Parity**: Oracle (`1.0`), Nop (`0.0`), and `gpt-6.2-sol medium` (`0.0`) all verified against identical `task_checksum = 95ef1d8961477d21ca53c1f5297d025115873fdc60a08b81c60581476fd9f34c` with `exception_info = null` and `reward_valid = true`.
- **Valid Execution Confirmed**:
  - Zero Harbor, Docker, or proxy errors (`trial.log`, `result.json`, `agent/codex.txt`).
  - The solver executed 29 turns / 12 shell/tool actions (`419,649` input tokens, `13,942` output tokens, `4,394` reasoning output tokens), inspected `CONTRACT.md`, `fairness_posthoc.py`, `smoke.py`, `Dockerfile`, and `trajectory.py`, implemented a complete two-module solution (`fairness_posthoc.py` + `study_linkage.py`), validated exact permutation marginals on `N=4`, and independently verified `run_single` on a full-size synthetic cohort (60 pilot / 640 target batches).
  - Passed **19 / 24** verifier checks, including **4 / 4** contract/invariant/determinism checks (`trajectory_digest_intact`, `trajectory_functional_extraction`, `run_single_edge_cases_and_zero_support`, `determinism_replay_site_00` with `0.0` diff), **all resource checks** (`452.79 MiB <= 3072 MiB`, `479.93s <= 580s`), and exact recomputation parity (`recompute_max_diff <= 1.2e-15` across all 12 sites).
- **Root Cause of Failure — Genuine Biomedical Signal-Processing & Statistical Linkage Complexity**:
  - The solver passed `R3_low_snr_coupled` (2/2), `R4_rel_drift_rare` (2/2), `R5_reversed_confound` (2/2), and 4 of 6 SLA metrics (`missing_rms`, `spurious_rms`, `outcome`, `routing`), but failed **2 SLA metrics** across **3 sites** (`site_01_R1_banding`, `site_02_R2_quad_drift`, `site_11_R6_compound`):
    - `exposure`: pooled `0.0691 > 0.0675` (`-2.39%`), worst `0.0825 > 0.0785` (`-5.11%`, `site_02_R2_quad_drift`).
    - `language`: pooled `0.0372 > 0.0340` (`-9.54%`), worst `0.0451 > 0.0417` (`-8.07%`, `site_02_R2_quad_drift`).
  - Technical diagnosis: `study_linkage.py` estimated fixed DCT whitening covariances primarily from the 60-batch pilot with `0.22` diagonal shrinkage and only applied a weak 36-mode local full-image adjustment, rather than pooling the full target cohort (including permutation-invariant batch totals) to identify and orthogonally project out the structured detector nuisance subspace (banding, correlated background, quadrant DC steps) per 10×10 quadrant and estimating per-acquisition quadrant noise variance in each quadrant's anatomical null space. Under strong banding (`R1`), quadrant drift (`R2`), and compound degradation (`R6`), residual mislinkage propagated into rare-tool conditional exposure and lexical disparity contrasts.
  - Zero task bugs, zero grader defects, and zero contract ambiguities found (`run_single` matched the verifier reference to `~1e-15` everywhere).

---

## 2. Final Provenance, Repo & Day-1 Anonymity Gate — PASS

- **Full-Text 2026 Paper & Official Repo**:
  - `paper.pdf`: Verified present (`2.5 MiB`, 11 pages, arXiv:2603.00777v2, 24 May 2026).
  - `paper.txt`: Verified present (`31,819 bytes >= 14,000 chars`).
  - `upstream-repo/`: Verified present at exact commit `311c0d3087afae7f2cab2afdf1e560c923d1142e` (`https://github.com/nanboy-ronan/duck`).
  - `PROVENANCE.md`: Verified present with 2026 venue record, concrete paper Sections/Equations/Figures/Tables ↔ upstream repo file crosswalk, and extract manifest (`trajectory.py` + `fairness_posthoc.py`).
- **Zero Provenance & Anonymity Leaks (`tasks/bme-308-miccai-ducx-decomposing-unfairness/`)**:
  - Recursive case-insensitive scan over all 15 files in the task directory confirmed **0** occurrences of paper title, `DUCX`, authors (`Zikang`, `Ruinan`, `Xiaoxiao`), venue (`MICCAI`), arXiv/DOI IDs, GitHub/GitLab URLs, upstream repo/tool identifiers (`nanboy`, `ronan`, `duck`, `medrax`, `chexbench`, `deepseek`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), host/group/paths (`spark-7873`, `labdata`, `/data/shared`), or domestic mirrors (`hf-mirror`, `modelscope`, `tsinghua`, `ustc`, `aliyun`). Only standard Apache 2.0 URL (`http://www.apache.org/licenses/`) appears in unmodified `environment/LICENSE`.

---

## 3. Final Decision

Task `bme-308-miccai-ducx-decomposing-unfairness` is **finalized** as **`sol62-medium-unsolved-0of1`** (`score: 97`, `harbor_oracle_reward: 1.0`, `harbor_nop_reward: 0.0`, `real_systems_verified: true`, `anonymity_clean: true`, `gpu_required: false`).
