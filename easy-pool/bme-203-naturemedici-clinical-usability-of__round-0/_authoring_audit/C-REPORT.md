# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-203-naturemedici-clinical-usability-of`

- **Task ID**: `bme-203-naturemedici-clinical-usability-of` (`T11_BHI`, stack: `neuro-signal`)
- **Verdict**: `ready_for_luna`
- **Audit Score**: `97 / 100`
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)
- **Publication Year & Venue**: `pub_year = 2026` (`seed_spec.json`), *Nature Medicine* (`10.1038/s41591-026-04488-2`).
- **Full-Text Paper Artifacts**:
  - `authoring/bme-203-naturemedici-clinical-usability-of/paper.txt`: exists on disk, `139,318` bytes (`>= 14,000` chars), header confirmed matching title, authors, venue, and DOI.
  - `authoring/bme-203-naturemedici-clinical-usability-of/paper.pdf`: exists on disk, valid PDF (`%PDF-1.5`, 31 pages).
- **Official Upstream Repository**:
  - `authoring/bme-203-naturemedici-clinical-usability-of/upstream-repo/` exists on disk; `git rev-parse HEAD` returns `4913bed369b37346b03b4cd030f2450b694fe5b9`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Traceability (`PROVENANCE.md`)**: Maps specific paper sections and line ranges (clinical endpoints, CT/DP/genomics modality dimensions `[11, 128, 768, 4]`, DLIF multimodal attention/cross-decoding architecture, total/reconstruction/Cox survival losses, and fairness/explainability/clinical usability study) directly to upstream repo files (`dlif_pipeline/MIL/mil/models/att_mil.py`, `dlif_pipeline/MIL/mil/_params.py`, `dlif_pipeline/pipeline/train/mask_modalities.py`, `data/features.json`), all confirmed present in `upstream-repo/`.
- **Substantive Code Integration on Critical Execution Path**:
  - Diffed `tasks/bme-203-naturemedici-clinical-usability-of/environment/att_mil.py` against upstream `dlif_pipeline/MIL/mil/models/att_mil.py`: direct Apache-2.0 adaptation preserving `Attention` and `MultiModal_Mixed_Attention_MIL` (`encode_all`, `decode_all`, `_masked_attention_scores`, `forward`, `reparameterize`), paired with upstream `MIL/model/torch_utils.py`.
  - Verifier enforces byte-exact SHA-256 preservation of `att_mil.py` up to `    # PANEL EXTENSION\n` (`9509` bytes, `1527c20f...`) and `MIL/model/torch_utils.py` (`80582190...`), registers forward hooks on all 14 PyTorch submodules (`encoders[0..3]`, `fc_mus[0..3]`, `decoders[0..3]`, `attention`, `head`), and verifies 10 independent component weight-perturbation probes.
  - Confirmed Role B's `ctrl2_standalone_bypass` (which reproduces exact `0.0` audit error using `F.linear`/`F.batch_norm` on `state_dict` without executing model modules) fails with `reward = 0.0` (`21/57` passed, `36` failed).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Ran case-insensitive regex scans across all files in `tasks/bme-203-naturemedici-clinical-usability-of/` (`instruction.md`, `task.toml`, `environment/**`, `tests/**`, `solution/**`) for paper title, author surnames (`Prelaj`, `Miskovic`, `Sacco`, `I3LUNG`), venue (`Nature Medicine`), DOI (`10.1038`, `41591`), GitHub/GitLab/arXiv/bioRxiv/Aalborg URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- Inspected `environment/LICENSE`: standard Apache 2.0 template only (`http://www.apache.org/licenses/`), zero author/repo attribution leaks.
- Inspected `task.toml`: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic Biomedical Engineering Computation**: Combines PyTorch inference through an oncology multimodal attention-MIL network (`[11, 128, 768, 4]` clinical/CT/slide/genomic features) for retrospective reader-study auditing—censoring-aware landmark calibration (`DCR`, `OS6`, `OS24`), Breslow/Cox tied-event partial-likelihood survival score across 4 clinical follow-up bands `(0,6], (6,12], (12,24], (24,∞)`, cross-modal autoencoder reconstruction MSE, and exact 6-order Shapley optional-modality attribution—with constrained multi-objective matched-pair assignment under exact 8-pattern joint test-availability balance.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically.
  - Peak RSS during full 192-cohort verification: `0.5489 GiB` (`< 3.0 GiB` limit).
  - Total verification runtime for oracle: `57.624s` vs `600s` timeout (`10.4×` margin).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Non-Triviality & No Recipe Leaks**: `allocate` requires minimizing 48 standardized audit imbalances (4 coupled blocks) across `P = 256` pairs under exact Eulerian balance across 8 modality masks, evaluated over 192 hidden cohorts spanning 12 populations / 6 clinical regimes. `CONTRACT.md` specifies exact definitions and SLAs without leaking any search/optimization algorithm.
- **100% Contract Fairness**: Every tensor dtype/shape, modality order, landmark/censoring/tie rule, survival band edge, SVD `Null(B^T)` scale and `0.4×` survival floor, `1e-16` global floor, coupled safety formula, and inclusive threshold is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
- **Oracle Headroom**:
  - Pooled SLAs: `+15.40%` (endpoint calibration), `+23.76%` (survival score), `+19.56%` (cross-modal error), `+15.76%` (optional test dependence) — all cleanly `>= 15%`.
  - Per-population coupled safety SLAs: `+22.58%` to `+29.98%` headroom.
- **Solution Cleanliness**: `solution/solve.sh` only edits below `# PANEL EXTENSION` in `att_mil.py` and compiles `solution/panel.cpp` (`panel.so`); deterministic fixed PRNG seed, no `/tests/` access, no network.
- **Wrong-Control Discrimination (Verified in `b-controls/results/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`7/57` pass).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`21/57` pass; fails hooks and audit gates despite `0.0` audit error).
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`41/57` pass; pooled `[0.240, 0.651, 0.944, 0.947]`).
  - `ctrl4_strong_competent` (inspected source: exact hooked audit + exact SVD `Null(B^T)` scales & survival floor + 8 Eulerian restarts + full greedy local search over self-loops, parallel-arc 2-cycles, and 2-loop pairs): `reward = 0.0` (`41/57` pass; fails ALL 4 pooled axes `[0.02156, 0.02747, 0.02671, 0.02378]` by 49%–76% and ALL 12 populations / 6 hidden regime families).
  - `ctrl5_audit_boundary_bug`: `reward = 0.0` (`37/57` pass).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
- **Timestamps Verified**: Last modification to `tasks/bme-203-naturemedici-clinical-usability-of/` was `2026-12-30 16:08:13`; Harbor `oracle` ran `16:08:28–16:09:57` and Harbor `nop` ran `16:10:04–16:10:49`.
- **Harbor `oracle`** (`synth/b-verify-jobs/bme-203-naturemedici-clinical-usability-of-oracle/bme-203-naturemedici-clinical-us__yumTzAZ`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `57/57` passed, `0` failed, `total_cohorts: 192`, `max_audit_abs_err: 3.55e-15`, `peak_rss_gib: 0.5489`, `total_verify_sec: 57.624`.
- **Harbor `nop`** (`synth/b-verify-jobs/bme-203-naturemedici-clinical-usability-of-nop/bme-203-naturemedici-clinical-us__N3ErDie`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `7/57` passed, `50` failed, `max_audit_abs_err: 105.796`, `total_verify_sec: 24.787`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)
1. **Block 0 Landmarks & Block 1 Tied-Death Survival Score (`tests/reference.py` L42–75)**:
   - Verified `T >= L` counts as `y = 1` even when `death == 1` at `T == L`; live censoring `T < L` sets all 4 landmark entries to `0.0`.
   - Verified distinct death times `t` are binned strictly into `(0,6]`, `(6,12]`, `(12,24]`, `(24,∞)`, with risk set `T_i >= t` including tied deaths and patients censored at `t`, numerically stabilized `exp(h - h_max)`, and zero division by event count. Exact match with `CONTRACT.md`.
2. **Block 2 Cross-Modal MSE & Block 3 Shapley Dependence (`tests/reference.py` L78–121)**:
   - Verified ascending lexicographic `(src, tgt)` with `src != tgt`, `recons[tgt][:, src, :]` MSE divided by target width, masked by `mask[:, src] & mask[:, tgt]` (preserving recorded all-zero feature vectors when `mask == True`).
   - Verified exact uniform average over all 6 permutations of `(1, 2, 3)` intersected with `rec_bits`, yielding exact zero for unavailable modalities. Exact match with `CONTRACT.md`.
3. **SVD `Null(B^T)` Scales, Survival Floor & Coupled Safety Score (`tests/reference.py` L155–241)**:
   - Verified `B` construction (`+= 1` for left code, `-= 1` for right code, yielding `0` on same-mask pairs), rank-deficient/rank-0 SVD projection onto `Null(B^T)`, survival-only `0.4×` per-`z`-coordinate band-mean floor, `1e-16` global floor, `(3*S_j + sum_{k!=j} S_k)/6` coupled safety score, and exact inclusive ceiling checks against all 8 thresholds in `CONTRACT.md`.
