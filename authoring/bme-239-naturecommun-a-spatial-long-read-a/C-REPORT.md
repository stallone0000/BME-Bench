# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-239-naturecommun-a-spatial-long-read-a` (Round 2 Post-Repair)

- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **98 / 100**
- **Defects**: None (`0` real defects)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding (IRON LAW) — PASS

- **Publication Record (`seed_spec.json`)**: `pub_year = 2025` (*Nature Communications* 2025, DOI `10.1038/s41467-025-63301-9`; prefetched full text is the 10 June 2025 bioRxiv version, DOI `10.1101/2025.06.10.658877`).
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-239-naturecommun-a-spatial-long-read-a/paper.pdf`: Valid PDF 1.7, 85 pages, 3,718,177 bytes (verified via `pdfinfo`).
  - `authoring/bme-239-naturecommun-a-spatial-long-read-a/paper.txt`: 153,156 bytes (`>= 14,000` chars required).
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified `git rev-parse HEAD` == `4fcbd0dff9e0ac068af308b6a99e296a2b5d34a7`, matching `seed_spec.json`, `PROVENANCE.md`, and `A-STATUS.json` verbatim.
  - Verified all mapped upstream files and symbols exist on disk under `upstream-repo/isoquant_lib/barcode_calling/`:
    - `indexers/base.py:19` (`KmerIndexer`)
    - `common.py:41,110,198` (`find_polyt_start`, `reverese_complement`, `detect_exact_positions`)
    - `callers/curio.py:27` (`CurioBarcodeDetector`)
    - `umi_filtering.py:114,193,243` (`UMIFilter`, `_construct_umi_dict`, `_process_duplicates`)
- **`PROVENANCE.md` & Critical-Path Source Integration**:
  - Maps concrete paper sections/lines (Fig. 1a split short-/long-read cDNA aliquots at lines 137, 159–166, 283–295; Fig. 3a–f and Methods lines 1313–1430) to upstream files and Round 2 / repair extensions.
  - `environment/anchors.py`, `environment/families.py`, and `environment/pipeline.py` directly integrate the upstream split-barcode detector, k-mer indexer, poly-T detector, reverse-complement helper, and splice-aware UMI duplicate reducer on the locked critical execution path (`Stream.push` → `BarcodeDetector.find_barcode_umi` → `UMIFilter._process_duplicates`).
  - Standalone bypass (`ctrl2_bypass`) fails `0.0` (caught at import/init by `tests/worker.py`).

---

## 2. Day-1 Anonymity, Freeze Integrity & Environment Hygiene — PASS

- **Full-Tree Anonymity & Hygiene Scan (`tasks/bme-239-naturecommun-a-spatial-long-read-a/**`)**:
  - **Zero** leaks of paper title, authors (`Foord`, `Prjibelski`, `Wen Hu`), venue (`Nature Communications`), DOIs (`10.1038`, `10.1101`, `658877`, `41467-025`), bioRxiv/arXiv IDs, upstream tool/repo names (`spl-isoquant`, `isoquant_lib`, `Curio`), or GitHub/GitLab URLs across `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`.
  - Only standard GPL v2 institutional copyright notices (`University of Helsinki`, `Saint Petersburg State University`) appear in `environment/LICENSE` and headers of `anchors.py`/`families.py`.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** symlinks anywhere in `tasks/bme-239-naturecommun-a-spatial-long-read-a/`.
- **Public Freeze & Fixed-Module Parity**:
  - All 12 public files (`instruction.md`, `task.toml`, `environment/*`) match their SHA-256 checksums in `PUBLIC-HANDOFF.md` byte-for-byte.
  - `tests/fixed_modules/{anchors.py, families.py, pipeline.py, smoke.py}` are byte-identical to `environment/{anchors.py, families.py, pipeline.py, smoke.py}` (`diff -u` empty).
- **`task.toml`**: Sets `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, with no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Resource Hygiene — PASS

- **Authentic Biomedical Engineering Computation**:
  - Genuine spatial long-read transcriptomics split-tag (8+6 bp around 18 bp linker, 21 bp primer, 30T poly-T tail) reconstruction, cross-aliquot (short-read fragment count + terminal fragment start vs. 4-batch causal online long-read stream) inference, splice-junction/3'-end-aware PCR duplicate family calling, recombinant cassette-insert rejection, and exon-count/span representative selection grounded directly in `spl-isoquant`.
  - Neither an offline JSONL puzzle nor a generic black-box ML wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `PYTHONDONTWRITEBYTECODE=1` and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs 100% offline deterministically.
  - `tests/worker.py` runs isolated `python3 -I` with `RLIMIT_AS = 2688 MiB` (`<= 3 GiB`), read-only clean staging (`0555`/`0444`/`0555`), and binary-pipe lockstep batch-by-batch IPC.
- **Oracle Integrity (`solution/`)**:
  - Audited `solution/solve.sh`, `solution/caller.py`, `solution/umi_filtering.py`, and `solution/infer.cpp`.
  - Compiles a legitimate C++17 banded probabilistic cassette profile aligner (`infer.so`) and performs causal online Bayesian clustering, UMI consensus, and recombinant vetting strictly through `Caller._find_barcode_umi_fwd` and `Filter._construct_umi_dict`.
  - Confirmed both prior Round 2 defects are cleanly resolved: `umi_filtering.py` enforces pairwise compatibility (`distance9 <= 2` + catalog/quality guards) rather than transitive over-merging, and `fit_offset()` estimates empirical within-gene fragment-start spread via per-key median + scaled MAD (`1.4826 * mad`) rather than hardcoding a fixed sigma. Zero cheating or `/tests/` access.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — PASS

- **Anti-Shortcut & No Recipe Leakage**:
  - `CONTRACT.md` defines the generative observation model, cassette layout, quality score distributions, interfaces, exact loss formulas, and 110 thresholds without leaking algorithm recipes (no DP lattice formulation, likelihood parameters, or clustering heuristics). Not self-fuzzable or self-certifiable.
- **100% Fairness & Headroom**:
  - Every tested requirement, unit/coordinate convention, tie-breaking rule `(num_exons, span, -read_id)`, exact binary64 accumulation rule, and all 110 passing thresholds (25 primary + 60 prep-condition `1.6×` + 25 combined) are explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
  - Tightest oracle binding headroom across all 110 continuous checks is **`+16.11%`** (`combined_crowd_lost_rep`: `0.110103 <= 0.131243`), with `+19.40%` on escape, `+23.11%` on spatial, `+23.31%` on family, and `+23.43%` on phantom (`>= 15%` required on all axes). Zero flaky host-load microbenchmarks.
- **Non-Trivial Discrimination (`B-REPORT.md` + `b-controls/roleb_v1/`)**:
  - All 8 wrong controls score **`0.0`**, including `nop` (`52/118`), `ctrl2_bypass` (caught on `anchors.BarcodeDetector.find_barcode_umi` tampering), `ctrl3_naive` (`20/118`), `ctrl4_strong_baseline` (`11/118`, verified genuinely competent indel-aware DP aligner + SR matching + cross-batch memory + directional UMI collapse + within-family exon filter), `a_decoupled_or_static` (`58/118`), `a_strong_competent_baseline` (`67/118`, native C++ aligner + splice + fragment evidence + history), and prior-round winners `a_r0_winner` (`30/118`, fails all 7 families) and `a_r1_winner` (`39/118`, fails all 6 scored families).

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Directly verified Role B's native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-239-naturecommun-a-spatial-long-read-a-oracle/bme-239-naturecommun-a-spatial-l__vwuxWdL`)**:
  - `verifier/reward.txt`: `1.0` (timestamp post-dates newest task file `tests/generator.py` by `+507.6s`).
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`.
  - `verifier/results.json`: `118/118` passed (`0` failed) across all 7 families (`structural_invariants: 8/8`, `primary_{wash,burst,crowd,reload,pooled}: 25/25`, `robustness_prep_conditions: 85/85`), `elapsed_sec = 37.923s` (`15.8×` margin under 600s timeout), `fatal_error = null`.
- **Nop (`bme-239-naturecommun-a-spatial-long-read-a-nop/bme-239-naturecommun-a-spatial-l__C4THnT9`)**:
  - `verifier/reward.txt`: `0.0` (timestamp post-dates newest task file by `+571.6s`).
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`.
  - `verifier/results.json`: `52/118` passed (`66` failed across all 6 scored families), `elapsed_sec = 35.354s`, `fatal_error = null`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS

1. **Exact Limit Parity (`tests/verify.py` vs `CONTRACT.md`)**: Parsed all 10 regime/pooled rows (50 primary + combined floats) from `CONTRACT.md` and verified exact binary64 equality with `verify.PRIMARY_LIMITS` and `verify.COMBINED_LIMITS`, plus `1.6 * comb_limits[m_i]` across the 60 prep-condition checks.
2. **Hidden Workload & Observation Model Invariants (`tests/generator.py` vs `CONTRACT.md`)**: Executed `generator.generate_panel` across 32 sampled panels spanning all 4 regimes (primary + additional; 17,564 reads = 14,526 authentic + 3,038 recombinant) and confirmed 100% conformance to whitelist bounds (`1..128`), distinct 14-bp tags, UMI format `[ACGT]{7}[ACG]{2}`, 2–3 disjoint exons in `[0, 4096]`, non-overlapping 240-bp end windows, quality bounds `[5, 23]`, fragment starts in `[0, 4096)` inside the terminal exon 25–210 bp upstream of the latent 3' end, and exact `(num_exons, span, -read_id)` representative ranking.
3. **Scorer & Causal Anti-Tamper Enforcement (`tests/verify.py`, `tests/worker.py`)**: Verified `score_panel` matches all 5 loss definitions (including exact binary64 increasing-ID `J(i)` accumulation and omitted-read handling), verified strict import-order snapshots of `anchors`/`families` before importing candidate modules, verified `RLIMIT_AS = 2688 MiB`, read-only clean workspace staging, input immutability checks, and exact built-in Python type checks (`type(...) is int/str/tuple/list`).
