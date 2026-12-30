# Role C Final Gate Adjudication Report — `bme-163-nature-telomere-to-telomere-assemb`

- **Task ID**: `bme-163-nature-telomere-to-telomere-assemb`
- **Subdomain / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`, `round = 0`)
- **Audit Score**: **`96 / 100`**
- **GPU Required**: **`true`** (`gpus = 1`, CUDA `cuda:0` enforced)
- **Verified UTC**: `2026-12-30T05:01:57Z`

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Trial Adjudication

Inspected trial `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-163-nature-telomere--r0-a1-1798604551/bme-163-nature-telomere-to-telom__tiagKxw`:

- **Execution Validity (`PASS`)**:
  - `result.json`: `exception_info = null`, `reward_valid = true`, `verifier_result.rewards.reward = 0.0`.
  - Agent ran cleanly for 20 min 55 sec (`04:22:39Z`–`04:43:34Z`), completing 115 turns / 104 command executions (`21,887` reasoning output tokens), rebuilding `/workspace/engine/target/release/longread_ec` offline and writing `gpu_infer/infer.py` + `gpu_infer/phasing.py` with live CUDA execution on NVIDIA GB10 (`peak_vram_mb = 33.25–61.49 MiB`).
  - Zero Harbor, Docker, proxy, authentication, rate-limit, or GPU infrastructure errors.
- **Root-Cause Analysis of `0/1` Failure (Genuine Algorithmic / Systems Engineering Complexity — No Task/Grader Bug)**:
  - The solver passed all 6 standalone Stage 1/2/3 probes (`F1_system_integrity`: `probe_elf_binary`, `probe_extract_cigar_tags`, `probe_extract_asym_paf`, `probe_extract_left_align`, `probe_extract_sv_and_max_overlaps`, `probe_standalone_consensus_gpu_cli`), confirming full contract clarity and container/CUDA health.
  - On the 12-regime hidden batch suite (`198` core reads, `~1,386` windows, `40–60` neighbors/regime, explicitly disclosed in `CONTRACT.md` §6), the solver's batch pipeline exceeded the `420 s` batch timeout (`batch_elapsed_sec = 420.32 s`, `rc = -9`, `peak_rss_mb = 1815.7 MiB` well below the `4096 MiB` container / `3072 MiB` budget — confirming timeout rather than OOM).
  - Direct code inspection of `agent/codex.txt` & `agent/trajectory.json` confirms this slowdown was caused by the solver's own engineering design flaws, not an unfair grader trap:
    1. In `engine/src/features.rs`, the solver replaced fractional coverage-scaled candidate selection with an unscaled absolute count threshold (`n >= 2` non-target reads out of `40–76`, plus expanding full homopolymer runs whenever `>= 2` reads had an indel), inflating `supported.npy` by **~20–31×** (`373` vs `12` rows on smoke; `32,798` rows across 30 windows = `~1,093` supported rows per 4096-bp window on its own 6-read synthetic test).
    2. In `gpu_infer/infer.py` + `gpu_infer/phasing.py`, the solver ran unbatched Python loops launching tiny per-block CUDA operations (`torch.linalg.eigh`, 12 k-means iterations, nested EM loops for `k=2..4`, 7 HMM iterations, quarter-window `refine_phase`, and `correct_tracts`) over these bloated tensors. On its own small 3-job `batch.tsv` (`18` reads × `5` windows = `90` windows of 16.8 kbp reads), execution took `66 s` (`3.67 s/read`, `0.73 s/window`), projecting to `~900–1,050+ s` across the 12 full 25–30 kbp hidden regimes — exceeding even `verifier.timeout_sec = 900.0 s`, whereas the Oracle completes all 12 hidden regimes in **`47.04 s`** (`8.93×` faster than the `420 s` batch cap) and all 5 Role B wrong controls complete within `< 60 s`.
    3. Additionally, in the solver's own synthetic indel probe (`probe_indels.py`), it missed `5/10` short deletion variants on `r1` and left residual pore-error substitutions on `4/6` reads in its 4-copy probe.

---

## 2. Absolute Final Gate — 2025–2026 Paper, Official Repo & Day-1 Anonymity

| Gate Requirement | Status | Verified Evidence |
| --- | --- | --- |
| `paper.txt` (`>= 14,000` chars) | **PASS** | `71,964` bytes (`1,793` lines) at `authoring/.../paper.txt`. |
| `paper.pdf` exists & valid | **PASS** | `715,344` bytes, PDF v1.4, 29 pages at `authoring/.../paper.pdf`. |
| `upstream-repo/` exists & pinned | **PASS** | Official `lbcb-sci/herro` checkout at pinned commit `c4d47a28d7e98aaa6bfc3f08c0e2b7be4be434af`. |
| `PROVENANCE.md` complete | **PASS** | Records exact 2026 *Nature* venue (`10.1038/s41586-026-10563-y`), May 2024 bioRxiv preprint metadata, and detailed Paper Sections/Equations/Lines ↔ Upstream Repo Files & Symbols mapping. |
| Zero provenance leaks in `tasks/.../` | **PASS** | Exhaustive case-insensitive grep across all files in `tasks/bme-163-nature-telomere-to-telomere-assemb/`: **0 matches** for paper title, authors, venue, DOI, URLs, or upstream branding (`herro`/`haec`/`lbcb`). |
| Zero anonymity / mirror leaks in `tasks/.../` | **PASS** | Exhaustive grep: **0 matches** for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, or domestic mirror URLs. |
| Native Harbor double baseline | **PASS** | Verified Oracle `reward = 1.0` (`23/23`, `batch_elapsed_sec = 47.04 s`, `peak_vram_mb = 54.58 MiB`) and NOP `reward = 0.0` (`5/23`). |

---

## 3. Final Decision

Task `bme-163-nature-telomere-to-telomere-assemb` passes every Real-BME-Systems, Provenance, Anonymity, Fairness, and Difficulty Gate requirement and is **finalized** as **`sol62-medium-unsolved-0of1`** (`score = 96`, `round = 0`).
