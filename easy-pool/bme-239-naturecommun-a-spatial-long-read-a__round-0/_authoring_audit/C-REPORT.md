# Role C Independent Quality, Real-BME-Systems & Anonymity Audit (`bme-239-naturecommun-a-spatial-long-read-a`)

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: None (`0` real defects)

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (IRON LAW) — PASS
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (Nature Communications, DOI `10.1038/s41467-025-63301-9`; linked bioRxiv full text posted 2025-06-10).
- **Full-Text Artifacts on Disk**:
  - `paper.pdf`: Valid PDF 1.7, 85 pages (verified via `file -L` and `pdfinfo`).
  - `paper.txt`: 153,156 chars / 2,016 lines (`>= 14,000` chars required).
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified `git rev-parse HEAD` == `4fcbd0dff9e0ac068af308b6a99e296a2b5d34a7` (exact match to `seed_spec.json` and `PROVENANCE.md`).
  - Verified remote: `https://github.com/algbio/spl-isoquant`.
- **PROVENANCE.md Grounding & Critical-Path Source Integration**:
  - Spot-checked `PROVENANCE.md` line citations against `paper.txt` (lines 318–325, 826–827, 1313–1328, 1372–1380) and confirmed exact upstream files exist under `isoquant_lib/barcode_calling/` (`callers/curio.py`, `indexers/base.py`, `common.py`, `umi_filtering.py`).
  - `environment/anchors.py` directly adapts `KmerIndexer`, `find_polyt_start`, `reverese_complement`, `detect_exact_positions`, and `CurioBarcodeDetector` (split 8+6 spatial tag around 18 bp linker, 21 bp primer, 30T poly-T tail, and `Bio.Align.PairwiseAligner` local alignment).
  - `environment/families.py` directly adapts `UMIFilter._process_duplicates` and exon-count/span representative ranking.
  - `environment/pipeline.py` locks the critical execution path through `BarcodeDetector.find_barcode_umi` and `UMIFilter._process_duplicates`; standalone bypass is enforced and verified (`ctrl2_bypass` fails with `0.0` in `0.127s`).

## 2. Day-1 Anonymity & Environment Hygiene — PASS
- Scanned the entire task tree (`tasks/bme-239-naturecommun-a-spatial-long-read-a/**`):
  - **Zero** paper title, author names, venue, DOI, bioRxiv/arXiv ID, project/tool names (`spl-IsoQuant`, `IsoQuant`, `Curio`), or GitHub/GitLab URLs in agent-visible files (`instruction.md`, `environment/**`, `task.toml`).
  - Only standard GPLv2 institutional copyright notices (`University of Helsinki`, `Saint Petersburg State University`) appear in `environment/LICENSE` and headers of `anchors.py`/`families.py`, matching GPLv2 obligations without leaking paper/author/repo/project identity.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** symlinks anywhere in `tasks/bme-239-naturecommun-a-spatial-long-read-a/`.
  - `task.toml` cleanly sets `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, with no `[verifier.environment]`.
  - `tests/fixed_modules/{anchors.py, families.py, pipeline.py}` are byte-for-byte identical to `environment/{anchors.py, families.py, pipeline.py}` (`diff -u` returned empty).

## 3. Real-BME-Systems Authenticity & Resource Hygiene — PASS
- **Authentic BME Computation**: Genuine spatial long-read transcriptomics split-tag demultiplexing, quality-aware indel/truncation/UMI consensus inference, gene-level PCR family reconstruction, and splice-aware representative selection grounded in the upstream `spl-isoquant` codebase. Not a synthetic stdin/stdout JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64` (verified ARM64 image, default root user), sets 2-thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and runs 100% offline deterministically.
  - `tests/worker.py` enforces `RLIMIT_AS = 2688 MiB` (`<= 3 GiB` RAM+VRAM), isolated `python3 -I`, read-only staged workspace (`a-w`), and removes `/tests` from `sys.path`.
- **Oracle Solution Integrity**: Inspected `solution/solve.sh`, `solution/caller.py`, `solution/umi_filtering.py`, and `solution/infer.cpp`. It compiles a legitimate C++17 banded probabilistic alignment & UMI voting library (`infer.so`) and integrates strictly via `Caller._find_barcode_umi_fwd` and `Filter._construct_umi_dict`. Zero cheating or `/tests/` access.

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — PASS
- **No Algorithm Leakage / Anti-Shortcut**: `CONTRACT.md` specifies the biological observation model, fixed anchor sequences, quality distributions, interface, and five evaluation losses without leaking algorithm recipes (no mention of Pair-HMM, forward-backward DP, clustering thresholds, or consensus heuristics).
- **Verified Role B Discrimination Matrix** (`authoring/.../b-controls/results/*/results.json`):
  - `ctrl1_nop`: `reward = 0.0` (`8/24`, fails all 12 regimes & 4/5 aggregates).
  - `ctrl2_bypass`: `reward = 0.0` (`1/3`, caught immediately by `ANTI_BYPASS` in `0.127s`).
  - `ctrl3_naive`: `reward = 0.0` (`7/24`, fails all 12 regimes & all 5 aggregates).
  - `ctrl4_strong_classical` (local linker alignment + full-WL edit + poly-T + UMI-tools directional): `reward = 0.0` (`7/24`, fails all 12 regimes & all 5 aggregates; spatial `0.12292`, identity `0.15628`, family `0.17212`, phantom `0.56437`, lost_rep `0.19124`).
  - `ctrl4b_strong_plus` (+ quality-weighted tags + exact-UMI truncation rescue): `reward = 0.0` (`7/24`, fails all 12 regimes & all 5 aggregates; spatial `0.05364`, identity `0.12627`, family `0.13472`, phantom `0.45753`, lost_rep `0.16487`).
  - `blind_ref` (independent blind reference built purely from `CONTRACT.md`): `reward = 1.0` (`24/24`, `62.37s`).

## 5. Native Harbor 0.28.0 Receipts Verification — PASS
Directly inspected Role B's Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-239-naturecommun-a-spatial-long-read-a-oracle/bme-239-naturecommun-a-spatial-l__wtjCsMW`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `24/24` passed (`0` failed), `runtime_sec: 48.358` (`12.4x` under `600s` timeout), aggregates:
    - `spatial = 0.006240 <= 0.0187` (**66.6%** headroom)
    - `identity = 0.020313 <= 0.05625` (**63.9%** headroom)
    - `family = 0.009009 <= 0.0301` (**70.1%** headroom)
    - `phantom = 0.046397 <= 0.155` (**70.1%** headroom)
    - `lost_rep = 0.047804 <= 0.133` (**64.1%** headroom)
- **Nop (`bme-239-naturecommun-a-spatial-long-read-a-nop/bme-239-naturecommun-a-spatial-l__5qezETH`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `8/24` passed (`16` failed: all 12 regimes and 4/5 aggregates), `runtime_sec: 40.211`.

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS
1. **Observation Model & Window Non-Overlap (`tests/sim.py` vs `CONTRACT.md`)**: Verified exact match of `PRIMER` (21 bp), `LINKER` (18 bp), `TAIL` (30T), UMI last-2-base `{A,C,G}` restriction, uniform quality ranges (`9..23` correct, `5..15` ins, `5..16` sub, `15` insert), exon coordinate bounds `[0, 4096]` with 2–3 disjoint exons and `+-4` bp jitter, and `sum(e-s) >= 240` guaranteeing non-overlapping `[:120] + [-120:]` windows across all 36 hidden panels and 4 edge panels.
2. **Metric Formulas, Tie-Breaking & Limits (`tests/metrics.py` vs `CONTRACT.md` & `families.py`)**: Verified `choose_rep` maximizes `(len(exons), span, -read_id)`, matching `families.py` (`strict >` over strictly increasing `read_id`). Verified Top-2 spatial mean `0.5 * (sp[0] + sp[1])`, Jaccard family disagreement `1 - mean(J(i))`, unrounded float comparisons, and all 10 aggregate/regime thresholds match `CONTRACT.md` verbatim.
3. **Anti-Bypass & Isolation (`tests/worker.py` + `tests/grade.py`)**: Verified regular-file staging (symlinks rejected), immutable `fixed_modules/` injection, `chmod a-w` staging dir, `RLIMIT_AS = 2688 MiB`, pre-import method snapshotting, subclass verification, and post-panel monkey-patch re-checking.
