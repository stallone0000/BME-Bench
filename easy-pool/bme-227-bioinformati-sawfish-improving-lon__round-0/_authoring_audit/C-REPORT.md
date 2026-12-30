# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-227-bioinformati-sawfish-improving-lon`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only, `gpus = 0`, `linux/arm64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects Found**: **0**

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Verification

| Check | Status | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json`: *Bioinformatics* (2025), DOI `10.1093/bioinformatics/btaf136`, *"Sawfish: improving long-read structural variant discovery and genotyping with local haplotype modeling"*. |
| `paper.txt` exists & `>= 14,000` chars | **PASS** | `authoring/.../paper.txt` exists on disk, **55,211 bytes**. |
| `paper.pdf` valid PDF | **PASS** | `file -L` / `pdfinfo` confirms valid PDF v1.4, **24 pages** (*Sawfish: Improving long-read structural variant discovery and genotyping with local haplotype modeling*, Chris Saunders). |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` = `85e8245b7ec2e7533eaefdaf8605a6b0f0c7d5aa` (`v2.3.1`), matching `seed_spec.json` and `PROVENANCE.md` identically. |
| `PROVENANCE.md` crosswalk verified | **PASS** | Independently verified all mapped upstream files exist in `upstream-repo/` (`src/bam_scanner.rs`, `src/cluster_breakpoints/break_builder.rs`, `src/breakpoint.rs`, `src/depth_bins.rs`, `src/refine_sv/assemble/spoa_assembler.rs`, `src/score_sv/mod.rs`, `src/prob_utils.rs`, `lib/spoa-rs/spoa-sys/spoa/src/{graph,sisd_alignment_engine}.cpp`, `include/spoa/graph.hpp`). License boundary transparently documented (only MIT-licensed `spoa` C++ engine reproduced; binary-only Rust sources excluded). |
| Substantive source integration on critical path | **PASS** | Shipped `spoa` C++ partial-order alignment engine (`AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2)`, `Graph::AddAlignment`, `Graph::GenerateMultipleSequenceAlignment`) builds from source offline and executes on every site of all 9,600 hidden blocks; `tests/verify.py` enforces exact SHA-256 on all 8 immutable files + 17,626-byte `src/graph.cpp` prefix (`standalone_bypass = 0.0`, 1/59). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible & task-tree scan**: Case-insensitive regex scan across all files in `tasks/bme-227-bioinformati-sawfish-improving-lon/` for paper title, author surnames (`saunders`, `eberle`, `belyeu`, `kronenberg`, `rowell`), venue (`bioinformatics`), tool/org names (`sawfish`, `pacificbiosciences`, `pacbio`), DOI/preprint IDs (`10.1093`, `btaf136`, `10.1101`, `608674`, `biorxiv`, `arxiv`), repository URLs (`github.com`, `gitlab.com`, `http://`, `https://`, `@`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), shared groups/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches (CLEAN)**.
- **`task.toml` check**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `timeout_sec = 600.0`, and **no** `[verifier.environment]` block.
- **Workspace hygiene**: No compiled binaries, no symlinks, no stray files in `environment/`.

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic BME Computation**: Executes genuine C++17 partial-order sequence graph alignment (`spoa` Needleman-Wunsch POA with `+1, -3, -2` scores), extracts site-level DNA templates/observations from the populated `spoa::Graph`, computes sequence-conditioned allele evidence accounting for soft-clipping, single-base indels, substitutions, and paralog aliasing, and solves joint nuclear-family diploid genotyping, Mendelian transmission, and multi-site haplotype phasing across 12 realistic long-read sequencing regimes. Not a stdin/stdout JSONL puzzle and not a black-box ML wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-compbio-gpu:arm64` and keeps default `root` user.
  - CPU-only (`gpus = 0`, no `docker-compose.yaml` required), `RLIMIT_AS = 1,400 MiB` (`<= 3 GiB` RAM+VRAM), `RLIMIT_FSIZE = 96 MiB`, thread-capped to 2 threads, 100% offline and byte-for-byte deterministic (verified via `boundary_24_deterministic_replay`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-shortcut & Non-leakage**: Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem. `environment/CONTRACT.md` specifies the generative measurement law, hard invariants, and scoring metrics/thresholds completely without leaking the exact O(L) prefix-suffix indel marginalization DP or the order-2 256-state family HMM + MBR decoding algorithm.
- **100% Fairness & Headroom**:
  - Verified programmatically that all 13 × 4 = 52 SLA limits in `tests/verify.py` match `environment/CONTRACT.md` to the exact decimal digit.
  - Verified all 8 immutable file SHA-256 digests and the 17,626-byte `src/graph.cpp` prefix SHA-256 in `tests/verify.py` match the shipped `environment/` files identically.
  - Minimum oracle headroom across all 52 continuous SLA metrics is **+18.04%** (Group 4 `Cis`, `>= 15%` required); pooled headroom is **+22.62% to +26.91%**. No host-load microbenchmarks.
- **Non-cheating Oracle**: `solution/solve.sh` only strips below `// BEGIN EXTENSION` in `/workspace/src/graph.cpp` and appends `solution/model.inc` and `solution/resolve.inc` (pure C++17 inference; zero `/tests/` reads or shortcuts).
- **Verified Role B Discrimination Controls** (checked directly from `authoring/.../b-controls/out_*/results.json`):
  - `nop`: reward **0.0** (`7/59` pass, fails all 13 scored families)
  - `standalone_bypass`: reward **0.0** (`1/59` pass, blocked at SHA-256 integrity gate)
  - `decoupled_static`: reward **0.0** (`7/59` pass, fails all 13 scored families)
  - `strong_2step` (competent baseline: exact site-wise 16-state Mendelian genotyping + read/Mendelian phasing + Viterbi single-indel evidence): reward **0.0** (`29/59` pass, fails all 13 scored families)
  - `strong_order1_hmm` (strong competent baseline: exact order-1 16-state family HMM decomposing span-2 reads + Viterbi single-indel evidence): reward **0.0** (`44/59` pass, fails 6 families: `regime_01`, `regime_02`, `regime_03`, `regime_04`, `regime_08`, `pooled_sla`)
  - `independent_bayes_ref` (Role B independent exact order-2 Bayes reference): reward **1.0** (`59/59` pass)

---

## 5. Native Harbor 0.28.0 Receipts Verification

Directly inspected `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-227-bioinformati-sawfish-improving-lon-{oracle,nop}` (no redundant Harbor re-run needed):

- **Oracle (`bme-227-bioinformati-sawfish-imp__G9VdvMV`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json` (job & trial): `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`59 / 59` passed** across all 16 families (`integrity_and_build` 3/3, `boundary_and_determinism` 2/2, `execution_and_format` 2/2, `regime_01..12` 48/48, `pooled_sla` 4/4).
  - Runtime & output: `build_sec = 4.141 s`, `generate_sec = 5.740 s`, `caller_sec = 7.180 s` (limit 470 s), `score_sec = 0.381 s`, `output_bytes = 19,272,135` (18.38 MiB vs 96 MiB limit).
  - Pooled scores: `GErr = 0.13028 <= 0.1700 (+23.4%)`, `GBrier = 0.18108 <= 0.2340 (+22.6%)`, `Path = 0.08333 <= 0.1140 (+26.9%)`, `Cis = 0.08334 <= 0.1120 (+25.6%)`.
- **Nop (`bme-227-bioinformati-sawfish-imp__7DWtN9h`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json` (job & trial): `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`7 / 59` passed** (fails all 52 SLA metrics across all 13 scored families).

---

## 6. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`)

1. **Generative Measurement Law (`sample_obs_seq`, `clip_seq`, `generate_block`)**:
   - Confirmed `split` switches between shared haplotype choice and per-site independent choice; `alias` flips recorded branch before clipping; `anchor` retains `[0, h)` for `+h` and `[len - h, len)` for `-h` with `abs(anchor) <= min(len(ref), len(alt))` and all template lengths strictly within `[4, 128]`; `gap` applies a single-base deletion (uniform position) or insertion (uniform boundary including ends, uniform `{A,C,G,T}`) with equal probability `gap/2`; `substitution` independently mutates every resulting base (including inserted bases) uniformly to one of 3 alternatives. Matches `CONTRACT.md` verbatim.
2. **Scoring Metrics & Lexicographic `Cis` Indexing (`verify.py` lines 768–806)**:
   - Confirmed nuclear family haplotype mapping `(A,B)`, `(C,D)`, `(A,C)`, `((A,B)[u], (C,D)[v])`.
   - Confirmed `GBrier` sums squared errors over `d in {0,1,2}` and divides by `4n`; `Path` computes per-individual block-global swap minimum `min(H(x,p)+H(y,q), H(x,q)+H(y,p))` divided by `8n`; `Cis` indexes lexicographic pairs `(i,j)` via `row_off = i*(2*n - i - 1)//2 + (j - i - 1)` and evaluates `(c_pred - 1{x[i]==x[j]})^2` strictly over true double-heterozygous pairs `G[i] == G[j] == 1`. Matches `CONTRACT.md` verbatim.
3. **Boundary & Determinism Enforcement**:
   - Confirmed 24 boundary blocks exercise `n in {3, 16}`, `m in {1, 240}`, `L in [4, 128]`, uncovered sites, `split in {0, 1}`, `alias in {0, 0.5}`, `gap=0`, `sub=0`, and `anchor` clipping (`0`, `+`, `-`), all strictly respecting contract invariants, followed by byte-for-byte replay determinism verification.

---

## 7. Verdict

All mandatory authenticity, paper/repo provenance, Day-1 anonymity, fairness, discrimination, and Harbor 0.28.0 verification gates pass with **0 defects** and score **96/100**. Approved as **`ready_for_luna`**.
