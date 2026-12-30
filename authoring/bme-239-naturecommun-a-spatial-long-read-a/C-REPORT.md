# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-239-naturecommun-a-spatial-long-read-a` (Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: **97 / 100**  
**Defects**: None (`0` real defects)

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (IRON LAW) — PASS
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (*Nature Communications* 2025, DOI `10.1038/s41467-025-63301-9`; prefetched full text is the 10 June 2025 bioRxiv version).
- **Full-Text Artifacts on Disk**:
  - `paper.pdf`: Valid PDF 1.7, 85 pages (verified via `file -L` and `pdfinfo`).
  - `paper.txt`: 153,156 bytes / 2,016 lines (`>= 14,000` chars required).
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified `git rev-parse HEAD` == `4fcbd0dff9e0ac068af308b6a99e296a2b5d34a7`, matching `seed_spec.json` and `PROVENANCE.md` verbatim.
  - Verified all referenced upstream source modules exist on disk under `isoquant_lib/barcode_calling/` (`callers/curio.py`, `indexers/base.py`, `common.py`, `umi_filtering.py`).
- **PROVENANCE.md Grounding & Critical-Path Source Integration**:
  - `PROVENANCE.md` maps concrete paper sections/lines (Fig. 1a split short-read/long-read cDNA aliquots at lines 137, 159–166, 283–295; Fig. 3a–f and Methods lines 1313–1430) to upstream files (`CurioBarcodeDetector`, `KmerIndexer`, `find_polyt_start`, `reverese_complement`, `detect_exact_positions`, `UMIFilter._construct_umi_dict` and `_process_duplicates`).
  - `environment/anchors.py`, `environment/families.py`, and `environment/pipeline.py` integrate these upstream components directly on the locked critical execution path (`Stream.push` → `BarcodeDetector.find_barcode_umi` → `UMIFilter._process_duplicates`). Standalone bypass is blocked and proven (`ctrl2_bypass` fails `0.0` in `0.105s` with `CALLER_OVERRIDED_FIND_BARCODE_UMI`).

## 2. Day-1 Anonymity, Freeze Integrity & Environment Hygiene — PASS
- **Full-Tree Anonymity Scan** (`tasks/bme-239-naturecommun-a-spatial-long-read-a/**`):
  - **Zero** leaks of paper title, author names, venue, DOI, bioRxiv/arXiv ID, project/tool names (`spl-IsoQuant`, `IsoQuant`, `Curio`), or GitHub/GitLab URLs across `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`.
  - Only standard GPLv2 institutional copyright notices (`University of Helsinki`, `Saint Petersburg State University`) appear in `environment/LICENSE` and headers of `anchors.py`/`families.py`, satisfying GPLv2 compliance without revealing paper, authors, venue, or repository identity.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** symlinks anywhere in `tasks/bme-239-naturecommun-a-spatial-long-read-a/`.
- **Public Surface Freeze**: All 12 public files match their SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte, and `tests/fixed/{anchors.py, families.py, pipeline.py}` are byte-for-byte identical to `environment/{anchors.py, families.py, pipeline.py}` (`diff -u` empty).
- **`task.toml`**: Sets `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and contains no `[verifier.environment]`.

## 3. Real-BME-Systems Authenticity & Resource Hygiene — PASS
- **Authentic BME Computation**: Genuine spatial long-read transcriptomics split-tag (8+6 bp around 18 bp linker, 21 bp primer, 30T poly-T tail) demultiplexing, cross-aliquot (short-read + long-read) 4-batch online streaming molecule calling with irrevocable commits, exon/splice-junction-aware PCR duplicate family reconstruction, and splice-aware representative selection grounded directly in `spl-isoquant`. Neither a synthetic JSONL puzzle nor a black-box ML wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` (verified `arm64`), keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and 2-thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and executes 100% offline deterministically.
  - `tests/worker.py` enforces `RLIMIT_AS = 2688 MiB` (`<= 3 GiB`), isolated `python3 -I`, read-only staged workspace (`a-w`), and causal batch-by-batch IPC (peak oracle RSS `36.84 MiB`).
- **Oracle Integrity**: Audited `solution/solve.sh`, `solution/caller.py`, `solution/umi_filtering.py`, and `solution/infer.cpp`. It compiles a legitimate C++17 banded probabilistic profile-alignment library (`infer.so`) and performs causal online Bayesian clustering/UMI consensus strictly through `Caller._find_barcode_umi_fwd` and `Filter._construct_umi_dict`. Zero cheating or `/tests/` access.

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — PASS
- **No Algorithm Leakage / Anti-Shortcut**: `CONTRACT.md` specifies the biological generative observation model, fixed sequences, quality score ranges, interfaces, and 35 exact SLA limits without leaking algorithm recipes (no DP lattice formulation, likelihood weights, or clustering thresholds). Not self-fuzzable or self-certifiable.
- **Verified Role B Round-1 Discrimination Matrix** (`authoring/.../b-controls/r1/results/*/results.json`):
  - `ctrl1_nop`: `reward = 0.0` (`51/79`, fails 28/35 limits).
  - `ctrl2_bypass`: `reward = 0.0` (`0/36`, caught in `0.105s` by `CALLER_OVERRIDED_FIND_BARCODE_UMI`).
  - `ctrl3_naive`: `reward = 0.0` (`44/79`, fails 35/35 limits).
  - `ctrl4_strong` (competent baseline: local linker alignment, quality-weighted ±1 shift tag scoring, SR exact/1-edit lookup, spatial prior, cross-batch memory, directional UMI clustering): `reward = 0.0` (`44/79`, fails all 35/35 limits across all 7 scopes).
  - `ctrl5_r0_winner` (archived Round-0 winning `gpt-6.2-sol medium` strategy): `reward = 0.0` (`46/79`, fails 33/35 limits across all 7 scopes).
  - `ctrl6_a_strong` (archived C++ strong baseline): `reward = 0.0` (`76/79`, fails `dropout` on `spatial -9.55%`, `identity -20.13%`, `lost_rep -17.55%`).

## 5. Native Harbor 0.28.0 Receipts Verification — PASS
Directly inspected Role B's native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-239-naturecommun-a-spatial-long-read-a-oracle/bme-239-naturecommun-a-spatial-l__72TsHP7`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `79/79` passed (`0` failed), `runtime_sec = 44.67` (`13.4×` under `600s` timeout), `peak_rss_mb = 36.84`, `fatal_error = null`.
  - All 35/35 SLA limits passed with minimum binding headroom **`+18.39%`** (`>= 15%` required):
    - `limit_crowd_lost_rep`: `0.109409 <= 0.134070` (`+18.39%`)
    - `limit_dropout_lost_rep`: `0.121429 <= 0.152930` (`+20.60%`)
    - `limit_dropout_spatial`: `0.051614 <= 0.066330` (`+22.19%`)
    - `limit_crowd_spatial`: `0.044217 <= 0.063000` (`+29.81%`)
    - `limit_reload_spatial`: `0.048374 <= 0.072170` (`+32.97%`)
- **Nop (`bme-239-naturecommun-a-spatial-long-read-a-nop/bme-239-naturecommun-a-spatial-l__RwjLqie`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `51/79` passed (`28` failed), `runtime_sec = 24.34`, `peak_rss_mb = 32.33`, `fatal_error = null`.

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS
1. **Exact SLA Threshold Parity (`tests/sim.py` vs `CONTRACT.md`)**: Parsed all 7 scopes × 5 metrics (`35` limits) from `CONTRACT.md` and confirmed exact binary64 float equality with `sim.LIMITS`.
2. **Hidden Workload & Observation Model Invariants (`tests/sim.py` vs `CONTRACT.md`)**: Executed `sim.generate_panel` across all 36 scored panels (`71,171` reads total, max `2,270` reads/panel, max `2,583` short-read records/panel) and all 6 structural probes; verified 100% conformance to whitelist bounds (`1..128`), UMI format `[ACGT]{7}[ACG]{2}`, quality bounds (`5..23`, uniform `9..23` correct / `5..15` ins / `5..16` sub / `15` insert), 2–3 disjoint exons in `[0, 4096]` with `±4` bp jitter and preserved surviving splice junctions, `clip_len in [0, 29]`, and non-overlapping 120+120 end windows (`len(full_seq) >= 240`).
3. **Metric Formulas, Representative Ranking & Causal Anti-Bypass (`tests/sim.py`, `tests/grade.py`, `tests/worker.py`)**: Verified exact match of all 5 loss formulas (`spatial`, `identity`, `family` Jaccard `1 - mean(J(i))`, `phantom`, `lost_rep`), representative tie-breaking `(len(blks), span, -rid)` matching `families.py`, causal batch-by-batch IPC (batch `e` released only after batch `e-1` commits and validates), strict built-in `str` validation prior to serialization, `RLIMIT_AS = 2688 MiB`, immutable `tests/fixed/*` staging, and pre-/post-push monkeypatch detection.
