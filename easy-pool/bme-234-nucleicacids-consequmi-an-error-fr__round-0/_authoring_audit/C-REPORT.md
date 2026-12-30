# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-234-nucleicacids-consequmi-an-error-fr`

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: None (`0`)

---

## 1. Strict 2025–2026 Paper & Official Upstream Repo Grounding Audit — **PASS**

- **Publication Year & Full-Text Verification**:
  - `seed_spec.json`: `pub_year = 2025` (valid within `2025–2026`), title *"ConSeqUMI, an error-free nanopore sequencing pipeline to identify and extract individual nucleic acid molecules from heterogeneous samples"*, venue *Nucleic Acids Research*, DOI `10.1093/nar/gkaf1304` (bioRxiv preprint `2025.04.03.647077`).
  - `paper.pdf`: verified valid PDF 1.6 document (43 pages), SHA-256 `d32e2761b02fff4f4e146f3cb2a0483729e62f2230666bbec54f3dc1fea796e6` matches `PROVENANCE.md`.
  - `paper.txt`: verified 92,476 bytes (`>= 14,000` chars), SHA-256 `5677aad16ac557b9c43d802b8ce99492aea469b1ad61866766c5b4984379b963` matches `PROVENANCE.md`. Spot-checked lines 1–30 and 118–155 confirming authentic full-text content describing ConSeqUMI consensus generation and Medaka integration.
- **Official Upstream Repository Verification**:
  - `upstream-repo/` exists with `origin = https://github.com/nanoporetech/medaka` and exact `HEAD = 31e396157d6eceb0289879ca499bdb6235eefa75` matching `seed_spec.json`.
  - `PROVENANCE.md` accurately maps paper sections/line numbers to upstream files (`src/medaka_counts.h`, `medaka/features.py` lines 927–991 `CountsFeatureEncoder._post_process_pileup`, `medaka/labels.py` lines 1053–1085 `HaploidLabelScheme.decode_consensus`, and `medaka/test/data/tandem/test.bam` / `test.bed`) and explicitly scopes what is derived vs. out of scope.
- **Critical-Path Source Integration**:
  - `environment/features.py` (`CountsFeatureEncoder._post_process_pileup` with `sym_indels = True`) and `environment/labels.py` (`HaploidLabelScheme.decode_consensus`) are integrated directly on the mandatory execution path via immutable `environment/pipeline.py`.
  - Verified against upstream `medaka/features.py` and `medaka/labels.py` source lines.
  - Role B's `ctrl2_bypass` control proves standalone bypass scores `0.0` (`4/44` pass; caught by SHA-256 preservation checks and direct standalone API calls to `CountsFeatureEncoder.project` and `HaploidLabelScheme.compress`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- Full recursive grep across `tasks/bme-234-nucleicacids-consequmi-an-error-fr/` (excluding standard verbatim `environment/LICENSE` and binary `tests/tiles.npz`) confirmed **zero** occurrences of:
  - Paper title, authors (`Zahm`, `Cranney`, `Gormick`, `Rondem`, `Schmitz`, `Himes`, `English`), venue, DOI (`gkaf1304`), bioRxiv/arXiv ID (`647077`), GitHub/GitLab URLs, repo/tool names (`ConSeqUMI`, `medaka`), or sample/chromosome identifiers (`HG002`, `chr20`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), internal paths (`/data/shared`), or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE` (Oxford Nanopore Technologies PLC Public License v2.0, required by upstream license terms) scanned separately: contains zero paper/repo/author/host leaks.
- `tests/tiles.npz` zip metadata verified clean: empty archive comment (`b''`), normalized `1980-01-01 00:00:00` timestamps, anonymous keys (`x0/p0` .. `x15/p15`).
- `task.toml` verified clean: `author_name = "BME-Bench"`, `category = "T05_CSB"`, no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit — **PASS**

- **Authentic Biomedical Engineering Computation**: Executes genuine nanopore bioinformatics consensus & resampling audit logic — strand-resolved pileup depth normalization and symmetric insertion-gap completion, strand-balanced support projection (`2(f+r)+min(f,r)`), haploid consensus decoding, exact global Levenshtein resampling-depth trajectories over 10 real aligned human nanopore genomic windows (`tests/tiles.npz`), and coupled 4-block combinatorial panel compression. Not an offline JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, and copies only starter workspace files.
  - CPU-only task (`gpu_required: false`, no `docker-compose.yaml` required), `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`.
  - Runs 100% offline deterministically on 2 threads (`OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=2`), peak combined memory `441.0 MiB << 3072 MiB` (`3 GiB`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit — **PASS**

- **Anti-Shortcut**: Coupled 4-block cardinality-constrained subpanel selection (`k` out of `N=256` paths over `8H` standardized diagnostic coordinates derived from exact Levenshtein edit trajectories) is a non-trivial NP-hard combinatorial balancing problem. `CONTRACT.md` specifies exact mathematical definitions and SLA limits without leaking closed-form optimization recipes.
- **100% Fairness & Headroom**:
  - Every coordinate convention, strand-support formula, tie-break rule (`*ACGT`), diagnostic `Z` definition (including gap-column confidence in `u, v`, population `ddof=0` std, `0.05` clamp, and `w[i,j]` on Block 2), starter prefix preservation requirement, determinism/stdout requirement, and inclusive numerical threshold is explicitly defined in `instruction.md` + `environment/CONTRACT.md`.
  - Oracle headroom exceeds `>= 15%` on every continuous SLA axis:
    - Pooled: B0 `+35.0%`, B1 `+51.0%`, B2 `+37.5%`, B3 `+18.2%`.
    - Worst-regime: B0 `+34.1%`, B1 `+47.7%`, B2 `+33.3%`, B3 `+24.9%`.
  - Runtime margin is `11.3×` (`53.094s` vs `600.0s` timeout), with zero host-load microbenchmarks.
- **Oracle Integrity**: `solution/solve.sh` compiles `align.cpp` (diagonal-frontier exact global Levenshtein) and `search.cpp` (multi-start 1-swap/2-swap Gram-matrix subset search), copies `engine.py`, and replaces only `raise NotImplementedError` in `features.py` and `labels.py`. Zero access to `/tests/` or `/logs/`.
- **Verified Wrong-Control Receipts (`authoring/.../b-controls/out_*`)**:
  - `ctrl1_nop`: `reward = 0.0` (`3/44` pass)
  - `ctrl2_bypass`: `reward = 0.0` (`4/44` pass; anti-bypass + exactness fail)
  - `ctrl3_decoupled` (exact encoder & C++ `Z`, optimizes Block 0 only): `reward = 0.0` (`28/44` pass; fails Blocks 1–3 pooled and all 10 regimes)
  - `ctrl4_strong_baseline` (exact encoder & C++ `Z`, greedy herding + exhaustive 1-swap across all 4 blocks): `reward = 0.0` (`28/44` pass; fails 3/4 pooled blocks, 3/4 worst-regime blocks, and all 10 regimes)
  - `ctrl5_multistart_1swap` (exact encoder & C++ `Z`, 10-restart C++ 1-swap across all 4 blocks): `reward = 0.0` (`43/44` pass; fails `pooled_support_uncertainty` `0.011612 > 0.01105`)

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check — **PASS**

### Verified Harbor 0.28.0 Artifacts (`synth/b-verify-jobs/`)
- **Oracle (`bme-234-nucleicacids-consequmi-a__ELsQu6W`)**:
  - `verifier/reward.txt = 1.0`, `result.json`: `exception_info = null`, `reward_valid = true`, `task_checksum = c7ee8349581c29605515a86bca7b77fddb74bc0e1c99a462903bb3eff59f91a0`.
  - `verifier/results.json`: `44/44` pass (`0` fail) across all 7 families (200 real nanopore windows + 15 contract/invariant/boundary/determinism cases + 19 SLA/resource checks), `elapsed_sec = 53.094s`, `peak_mem = 441.0 MiB`.
- **Nop (`bme-234-nucleicacids-consequmi-a__pKoYiYs`)**:
  - `verifier/reward.txt = 0.0`, `result.json`: `exception_info = null`, `reward_valid = true`, matching `task_checksum`.
  - `verifier/results.json`: `3/44` pass (`41` fail), `elapsed_sec = 21.172s`.

### Ground-Truth Spot-Checks (`tests/verify.py` & `tests/hidden_suite.py` vs `CONTRACT.md`)
1. **Starter Code Preservation Hashes**: Independently recomputed SHA-256 of `environment/pipeline.py` (`9cdb7928...`) and the starter prefixes of `environment/features.py` (`db7a1504...`) and `environment/labels.py` (`f9f25246...`) through the final method docstrings — all three match `tests/verify.py` constants identically and align with `CONTRACT.md`.
2. **Strand-Support & Indel Symmetry (`ReferenceOracle.decode_window`)**: Verified exact column mapping (`rev=[8,0,1,2,3]`, `fwd=[9,4,5,6,7]`), support formula `2(f+r)+min(f,r)`, `sym_indels` deletion completion (`parent_major_depth - minor_depth`), and `*ACGT` first-maximum argmax tie-breaking against both `CONTRACT.md` and `environment/features.py` / `pipeline.py`.
3. **Diagnostic Tensor `Z` & Block RMSE (`compute_Z`, `window_block_errors`, `direct_decoder_compress_invariants`)**: Verified exact inclusion of gap-column uncertainty `q = 1 - confidence` across all `M` columns, `ddof=0` population standard deviation with `0.05` floor on `w` and `0.15` floor on block standardization, `w[i,j]` weighting on Block 2 (`t = lev(S, B)` with `B = F` at `j = H-1`), exact inclusive pooled/regime limits, and supported dimension bounds (`R in [2,64], M in [1,768], N in [2,256], H in [1,8], 1 <= k < N`) in `hidden_suite.py`.

---

## 6. Final Determination

All authenticity, paper/repo provenance, anonymity, fairness, anti-shortcut, wrong-control discrimination, and native Harbor 0.28.0 baseline criteria pass with zero defects. **Approved as `ready_for_luna` (score 96/100).**
