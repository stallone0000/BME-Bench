# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-234-nucleicacids-consequmi-an-error-fr`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu`
- **Verdict**: `ready_for_luna`
- **Audit Score**: `96 / 100`
- **Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Seed & Publication Year**: Verified `seed_spec.json` (`pub_year = 2025`, *Nucleic Acids Research*, DOI `10.1093/nar/gkaf1304`).
- **Full-Text Paper Artifacts on Disk**:
  - `paper.pdf`: Verified valid PDF 1.6 (`%PDF-1.6`, 43 pages, `3,326,874` bytes, SHA-256 `d32e2761...` matching `PROVENANCE.md`).
  - `paper.txt`: Verified `92,476` bytes (`>= 14,000` chars, SHA-256 `5677aad1...` matching `PROVENANCE.md`).
- **Official Upstream Repository**:
  - `upstream-repo/` exists on disk with exact `HEAD = 31e396157d6eceb0289879ca499bdb6235eefa75` and `origin = https://github.com/nanoporetech/medaka`.
  - `PROVENANCE.md` accurately maps paper sections/lines (Materials & Methods, De novo consensus sequence generation, Nanopore sequence data processing, Results, Figs. S2–S3 / 3–6) to upstream source files (`src/medaka_counts.h`, `medaka/features.py` lines 927–991, `medaka/labels.py` lines 1053–1085, and `medaka/test/data/tandem/test.bam` + `test.bed`), with exact SHA-256 checksums verified on disk.
- **Substantive Critical-Path Integration**:
  - `environment/features.py` directly preserves and executes upstream `CountsFeatureEncoder._post_process_pileup` (symmetric strand-specific indel deletion backfill across minor insertion columns).
  - `environment/labels.py` directly preserves and executes upstream `HaploidLabelScheme.decode_consensus` and `_phred`.
  - `environment/pipeline.py` drives both on real aligned human nanopore read windows (`tests/tiles.npz`, 10 real loci extracted from `test.bam`).
  - `tests/verify.py` enforces byte-exact starter hashes (`pipeline.py` and `features.py`/`labels.py` prefixes through method docstrings) plus a runtime call trace (`post=1, proj=1, dec=1, comp=1`). Role B's `r1_ctrl2_bypass` control proves standalone bypass scores `0.0` (`6/48` checks, `9/10` families failed).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - `0` leaks of paper title, authors, venue, DOI, bioRxiv/arXiv ID, GitHub/GitLab URLs, `ConSeqUMI`, `medaka`, `HG002`, or `tandem`.
  - `environment/LICENSE` is the verbatim Oxford Nanopore Technologies PLC Public License v2.0 required for upstream code compliance and contains zero paper/repo/URL leaks.
- **Entire Task Directory (`tasks/bme-234-nucleicacids-consequmi-an-error-fr/`)**:
  - `0` hits for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `0` symlinks inside the task directory.
  - `tests/tiles.npz` zip headers carry normalized `(1980, 1, 1, 0, 0, 0)` timestamps and empty comments.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource limits (`cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`).

---

## 3. Real-BME-Systems Authenticity Gate

- **Container & Execution**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, retains default root user, requires no network access, runs deterministically on 2 CPU threads, and peaks at `156.2 MiB` RAM (`<< 3 GiB`, `0` CUDA bytes).
- **Authentic Biomedical Engineering Computation**: Executes genuine nanopore pileup feature post-processing, strand-balanced consensus calling (`2(f+r) + min(f,r)`), global unit-cost Levenshtein convergence/length-drift/uncertainty trajectory diagnostics across resampling read depths on real human nanopore alignments, and irreversible 3-capacity nested endpoint-balanced archive selection under dual review protocols (uninterrupted + stopped replay). Not a synthetic JSONL puzzle and not a generic ML `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Leakage**: `environment/CONTRACT.md` specifies exact coordinates, diagnostics, read-representation invariants, stopped-replay semantics, and inclusive ceilings without leaking the bipartite matching / alternating-cycle / Gram-matrix / SA solution recipe.
- **Oracle Integrity (`solution/`)**: Inspected `solve.sh`, `engine.py`, `search.cpp`, and `align.cpp`. Pure offline local implementation; zero reads of `/tests/` or `/logs/`, zero hardcoded windows, deterministic C++17 kernels.
- **Oracle Headroom**:
  - Pooled 560-window headroom: `16.91%` (`full_bin_error`), `22.30%` (`length_drift`), `18.25%` (`next_depth_change`), `15.41%` (`support_uncertainty`) — all `>= 15%`.
  - Per-regime headroom: `17.48%–30.23%` across all 16 `(regime, block)` pairs.
  - Runtime headroom: `600.0s / 142.81s = 4.20x`.
- **Verified Role B Control Matrix (`b-controls/out_r1_ctrl*`)**:
  - `r1_ctrl1_nop`: `0.0` (`4/46`, `10/10` families failed)
  - `r1_ctrl2_bypass`: `0.0` (`6/48`, `9/10` families failed)
  - `r1_ctrl3_decoupled_r0_style` (Round 0 winning strategy): `0.0` (`19/48`, `6/10` families failed)
  - `r1_ctrl4_strong_unint_only` (competent C++ alternating-cycle SA optimizing uninterrupted protocol only): `0.0` (`33/48`, `5/10` families failed)
  - `r1_ctrl5_strong_seq_3stage` (competent C++ alternating-cycle SA optimizing both protocols sequentially `M1 -> M2 -> M3`): `0.0` (`40/48`, `5/10` families failed)
  - `r1_ctrl6_strong_24cyc_joint` (competent joint 3-layer 2/4-cycle steepest descent): `0.0` (`28/48`, `5/10` families failed)

---

## 5. Native Harbor 0.28.0 Receipts Verification

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `2026-12-30 23:18:03` / `23:18:24` strictly postdate the latest task file edit at `23:15:16`):

- **Oracle (`bme-234-nucleicacids-consequmi-an-error-fr-oracle`)**:
  - `verifier/reward.txt == 1.0`, job & trial `result.json` have `exception_info: null`.
  - `verifier/results.json`: `48 / 48` passed across all 10 hidden families (560 real nanopore windows + 16 unit/boundary/determinism probes), `elapsed_sec = 142.81s`, `peak_memory = 156.2 MiB`.
- **Nop (`bme-234-nucleicacids-consequmi-an-error-fr-nop`)**:
  - `verifier/reward.txt == 0.0`, job & trial `result.json` have `exception_info: null`.
  - `verifier/results.json`: `4 / 46` passed (`42` failed), `elapsed_sec = 2.576s`, `peak_memory = 89.9 MiB`.

---

## 6. Ground-Truth Spot-Check of Tricky Hidden Assertions vs `CONTRACT.md`

1. **Stopped-Replay Horizon & Retrospective Snapshot (`tests/ref_lev.cpp:74-81`, `tests/verify.py:165-168`)**: Verified `stop_j` takes the smallest `j in [1, H-1]` where ungapped calls at `j-1` and `j` match (excluding the full bin), defaulting to `H-1`, and `X[1]` indexes `Z` at `min(j, stop_j)` preserving the full diagnostic snapshot (including `t` and `w`). Exact match with `CONTRACT.md`.
2. **Uncertainty & Confidence Weight (`tests/verify.py:139-146`)**: Verified `q = 1 - confidence` across all `M` columns including called gaps, `u = ln(1 + sum(q))`, `v = ln(1 + sum(q^2))`, population std (`ddof=0`) over all `N` paths at each depth with `max(sigma, 0.05)` floor, and `w = 1 / (1 + exp((u - mu) / max(sigma, 0.05)))`. Exact match with `CONTRACT.md`.
3. **3-Capacity Nested Endpoint Coverage & Block Error Formula (`tests/verify.py:187-218`)**: Verified `validate_archive_representation` checks exact count `m` for every read in both column `0` and column `R-1` across prefixes `mR` for `m in {1, 2, 3}`, only enforced when `k = 3R` and both endpoints are balanced (explicitly skipped on `unbalanced_paths_k_eq_3R`). Verified `compute_window_block_errors` uses `ddof=0`, `max(0.15, std)`, multiplier `m`, denominator `12 * H` (`2 * 3 * H * 2`), and takes square root prior to averaging across windows. Exact match with `CONTRACT.md`.

---

## Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, discrimination, and Harbor receipt gates pass with zero defects. Approved as `ready_for_luna`.
