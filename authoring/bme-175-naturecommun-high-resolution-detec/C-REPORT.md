# BME-Bench Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-175-naturecommun-high-resolution-detec`

**Verdict:** `ready_for_luna`  
**Audit Score:** `98 / 100`  
**Defects:** `0`  
**Harbor 0.28.0 Receipts Verified:** `oracle = 1.0` (`89/89` checks, `53.28s`, `492.58 MiB` RSS), `nop = 0.0` (`2/4` checks, `0.77s`), `exception_info = null` on both.

---

## 1. Strict 2025–2026 Full-Text Paper + Official Upstream Repo Verification

- **Publication Metadata (`seed_spec.json` & `PROVENANCE.md`)**: PASS.
  - Paper: Y. Zhao et al., *"High-resolution detection of copy number alterations in single cells with HiScanner"*, *Nature Communications* **16**, 5477 (2025), DOI `10.1038/s41467-025-60446-5`, `pub_year = 2025`.
  - Full-text disk artifacts verified:
    - `authoring/bme-175-naturecommun-high-resolution-detec/paper.txt`: exists (`76,284` chars, well above the `14,000`-char floor; header verified).
    - `authoring/bme-175-naturecommun-high-resolution-detec/paper.pdf`: exists (valid unencrypted 26-page PDF 1.4, `3,349,476` bytes).
  - `PROVENANCE.md` provides a concrete method crosswalk mapping paper sections/figures/equations (Fig. 1–5, Methods lines 468–493, 494–520, 522–540, 542+) to specific upstream repo modules (`hiscanner/utils/preprocessing.py`, `hiscanner/pipeline/ado.py`, `hiscanner/pipeline/segmentation.py`, `hiscanner/resources/tools/singlesample_seg/MBIC-seq_v0.1.5/bin.c`, `hiscanner/utils/postprocessing.py`, `hiscanner/pipeline/cnv.py`).
- **Upstream Repository & Critical Execution-Path Integration**: PASS.
  - `authoring/bme-175-naturecommun-high-resolution-detec/upstream-repo/` exists and `git rev-parse HEAD` matches `seed_spec.json` `head_sha` (`8a68c6a61f50f283e38d7021a4d5b2ef4feae6a7`) exactly.
  - Direct inspection confirmed all referenced upstream source files exist and that `environment/preprocessing.py:prep_input_table` and `environment/postprocessing.py:{pairsum, STATES, infer_ploidy, merge_adjacent_bins}` directly preserve the upstream allele/depth preparation, integer dosage state-space construction, batched `logsumexp` likelihood normalization, and maximal-run export on `environment/pipeline.py`'s critical execution path.
  - Anti-bypass verified: Role B's `02_standalone_bypass` control scored `0.0` (21/89), caught by protected SHA-256 prefix verification, `evidence_tensor_informative`, `stage_isolation_no_side_channel` (interleaved `evidence(B)` before `infer_ploidy(ll_A)`), and `direct_segment_independence`.

---

## 2. Day-1 Anonymity, Hygiene & Container Compliance

- **Full-Tree Anonymity & Leak Scan**: PASS (`anonymity_clean = true`).
  - Case-insensitive scan across the entire `tasks/bme-175-naturecommun-high-resolution-detec/` directory for paper title/tool name, authors, venue, DOI/PMID, bioRxiv/arXiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs returned **zero matches** across all agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `solution/**` (only a benign internal docstring `"bme-175"` in hidden `tests/verifier_main.py:1`).
  - All 8 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. No symlinks, `__pycache__`, `.pyc`, or stray `README.md` files exist in the task tree.
- **Metadata & Container Spec**: PASS.
  - `task.toml`: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no `[verifier.environment]`**.
  - `environment/Dockerfile`: uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, pins single-threaded BLAS/OpenMP, runs 100% offline deterministically on CPU, and peaks at `492.58 MiB` RSS (`16.0%` of the `3 GiB` memory budget).

---

## 3. Real-BME-Systems Authenticity & Anti-Shortcut Audit

- **Authentic Biomedical Engineering Computation**: PASS (`real_systems_verified = true`).
  - Implements genuine single-cell whole-genome DNA sequencing (scDNA-seq) allele-specific copy number inference combining phased germline heterozygous read counts (`A`, `B`, `TOTAL`, `pBAF`, `BAF`, `MAJOR`, `MINOR`) and mappability-normalized read depth (`OBS`, `EXP`, `RDR`), accounting for unobserved cell library offsets, spatially correlated locus bias waves, Poisson-lognormal depth overdispersion, beta-binomial allelic dispersion with symmetric local phasing error, persistent single-homolog allelic dropout (`7.5%` retention), copy-neutral LOH `(2,0)` vs balanced diploid `(1,1)` and high-dosage states, and partial/full clonal lineage sharing.
  - Neither a stdin/stdout JSONL puzzle nor a black-box `sklearn`/`PyTorch` wrapper; not self-fuzzable or self-certifiable.
- **No Recipe Leakage & Solution Integrity**: PASS.
  - `environment/CONTRACT.md` specifies exact physical/statistical observation conventions, coordinates, state indices, interface contracts, structural invariants, probe checks, and all 10 accuracy ceilings without leaking inference recipes.
  - `solution/solve.sh` strictly appends `solution/preprocessing.py` and `solution/postprocessing.py` below `# EDIT BELOW`, never accesses `/tests/`, and runs deterministically on CPU.
  - The oracle solution is mathematically principled (diploid-anchored variance-weighted two-way cell/locus normalization with uncertainty propagation, Newton-Laplace Poisson-lognormal integral, orientation-marginalized beta-binomial evidence, 57-state duration × persistent-dropout scaled forward-backward HMM with panel Baum-Welch estimation, leave-one-out lineage boundary coupling with bounded per-tract carrier-odds evidence, and constrained posterior-risk DP decoding).
- **Wrong-Control & Competent-Baseline Discrimination**: PASS.
  - Verified all 5 Role B control logs in `authoring/.../b-controls/logs/` scored `0.0`:
    - `01_nop`: `0.0` (`2/4`)
    - `02_standalone_bypass`: `0.0` (`21/89`, fails 14 families including anti-bypass)
    - `03_decoupled_naive`: `0.0` (`32/89`, fails all 12 regimes + pooled)
    - `04_strong_competent_baseline` (4-round median polish + exact 7.5% dropout Beta-Binomial + 21-state Viterbi + 2-pass sibling vote): `0.0` (`55/89`, fails 11/12 regimes + all 5 pooled metrics)
    - `05_strong_gh_fb_baseline` (7-pt Gauss-Hermite Poisson-lognormal + diploid-masked polish + exact Beta-Binomial + 21-state forward-backward + 2-pass soft lineage sharing + legal DP): `0.0` (`74/89`, fails 7/12 regimes + 3/5 pooled metrics: `shared_miss=0.0917`, `altered_bin_error=0.0321`, `breakpoint_error=0.1878`).

---

## 4. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check

- **Harbor 0.28.0 Artifacts Inspected** (no redundant re-run required; task checksums match and no task files were modified after Harbor runs):
  - **Oracle** (`synth/b-verify-jobs/bme-175-naturecommun-high-resolution-detec-oracle/bme-175-naturecommun-high-resolu__B7xCoa7/`):
    - `verifier/reward.txt = 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`, `task_checksum = 1ae6d9c2b7f436f02fe9b5ff334a1877b4aa4d9153da16f0147a6f3ee58e2932`.
    - `verifier/results.json`: `89/89` passed across all 16 families (`elapsed_sec = 53.281s` vs `600s` timeout = `11.3×` margin; `peak_rss_mib = 492.58 MiB`).
    - Pooled headroom: `private_miss +19.63%`, `shared_miss +35.42%`, `false_discovery +22.18%`, `altered_bin_error +23.06%`, `breakpoint_error +19.46%` (all comfortably `>= 15%`).
    - Per-regime headroom: 59/60 regime checks exceed `15.65%` headroom; the single tightest stress cell (`R12_coupled_adversarial_stress` `private_miss`: `140/691 = 0.2026 <= 0.2380`) sits at `+14.87%` (within 1 event of 15% on this rotated seed draw, and `+19.6%`–`+28.3%` across four additional unseen seed draws in `A-REPORT.md`).
  - **Nop** (`synth/b-verify-jobs/bme-175-naturecommun-high-resolution-detec-nop/bme-175-naturecommun-high-resolu__gM8txhX/`):
    - `verifier/reward.txt = 0.0`, `exception_info: null`, `reward_valid: true`, identical `task_checksum`, `2/4` checks passed (`NotImplementedError` on `evidence`).

- **Direct Spot-Check of Tricky Hidden Assertions vs `CONTRACT.md`**:
  1. **Exact Event Matching (`tests/scoring.py:137-146`)**: Matches same `(cell, major, minor)` with exact integer `5 * inter >= 3 * union` (inclusive bin lengths, zero for touching-only). Because disjoint intervals with `IoU >= 3/5` admit at most one match per side, matching is mathematically unique with zero tie ambiguity. Exact match with `CONTRACT.md`.
  2. **Breakpoint Symmetric Difference (`tests/scoring.py:168-171`)**: Exact XOR of `state_mat[:, 1:] != state_mat[:, :-1]` divided by `sum(pred_bp) + sum(true_bp)` with `0/0 -> 0.0` and zero positional tolerance or end markers. Exact match with `CONTRACT.md`.
  3. **Direct `post.segment` Synthetic Probe (`tests/verifier_main.py:159-174, 305-343`)**: Sets favored dosage log-weight `0.0` and competing `-8.0` on 21-bin shared (`15..35`) and private (`80..100`) intervals, checking central 17 bins (`17:34`, `82:99`) `>= 15`/carrier average and 8 background cells `>= 18/21` average plus structural legality (`len >= 3`, `>= 1` BG bin gap). Exact match with `CONTRACT.md`.
  4. **Physical Generator & Threshold Alignment (`tests/generator.py`, `tests/scoring.py`)**: `DROPOUT_RETENTION = 0.075`, sole-homolog immunity (`c_min > 0`), `Poisson(EXP * 0.5 * d_tot * exp(alpha + beta + eps))`, orientation-flipped Beta-Binomial with symmetric assignment error, probe shapes `{(16,128), (16,192), (24,256)}`, and all 10 pooled/regime limits match `CONTRACT.md` identically.

---

## 5. Final Decision

All mandatory authenticity, provenance, anonymity, fairness, anti-bypass, competent-baseline discrimination, and native Harbor 0.28.0 receipt checks pass with **zero real defects**. Approved as **`ready_for_luna`**.
