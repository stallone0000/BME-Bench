# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-163-nature-telomere-to-telomere-assemb`

- **Task ID**: `bme-163-nature-telomere-to-telomere-assemb`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Real Defects Found**: **`0`**

---

## 1. Iron Law — 2025–2026 Paper + Official Upstream Repo Verification

| Check | Status | Evidence |
| --- | --- | --- |
| Publication year `in (2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026`, `venue = "Nature"`, `doi = "10.1038/s41586-026-10563-y"`. |
| `paper.pdf` exists & valid PDF | **PASS** | Valid PDF document v1.4, 29 pages (`699 KiB`) at `authoring/.../paper.pdf`. |
| `paper.txt` exists (`>= 14,000` chars) | **PASS** | `71,964` bytes at `authoring/.../paper.txt`. |
| `PROVENANCE.md` Paper ↔ Repo Mapping | **PASS** | Maps concrete paper sections/figures/tables/lines (`Methods — Data preprocessing`, `Feature generation`, `Model architecture & training` lines 1271–1287, `Consensus` lines 1314–1322, `Fig. 1`, `Tables 1–2`) directly to upstream Rust files & symbols (`src/haec_io.rs`, `src/overlaps.rs`, `src/aligners.rs`, `src/windowing.rs`, `src/features.rs`, `src/inference.rs`, `src/consensus.rs`, `src/lib.rs`). |
| `upstream-repo/` exists with exact `head_sha` | **PASS** | `git -C authoring/.../upstream-repo rev-parse HEAD` == `c4d47a28d7e98aaa6bfc3f08c0e2b7be4be434af` (matches `seed_spec.json` & `PROVENANCE.md`). |
| Substantive source-code integration on critical path | **PASS** | 9 Rust modules (`2,365` LOC) in `environment/engine/src/` adapted directly from `upstream-repo/src/` (`aligners.rs`, `overlaps.rs`, `windowing.rs`, `features.rs`, `consensus.rs`, `seq_io.rs`, `lib.rs`, `main.rs`, plus `npy_io.rs`), compiled into native `aarch64` ELF `/workspace/engine/target/release/longread_ec`. Critical-path execution enforced by `probe_elf_binary`, standalone `extract`/`consensus` probes, and `probe_antibypass_stage3_replay`; Role B's `standalone-bypass` control scores `0.0` (`4/23`). |

---

## 2. Day-1 Anonymity & Hygiene Check

- **Zero Provenance / Identity Leaks**: Full recursive case-insensitive grep across all files in `tasks/bme-163-nature-telomere-to-telomere-assemb/` returned **0 matches** for:
  - Paper title (`telomere-to-telomere`), authors (`stanojevic`, `dehui`, `florez`, `sikic`), venue (`nature.com`), DOI/preprint IDs (`10.1038`, `10.1101`, `s41586`, `594796`), arXiv/bioRxiv, GitHub/GitLab URLs, or upstream branding (`herro`, `haec`, `lbcb-sci`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/engine/LICENSE.txt` retains the required license text with zero URLs, repo names, or author names.
  - No task-root `README.md` or stray authoring artifacts exist in `tasks/.../`.
- **`task.toml` Compliance**: `version = "1.0"`, `author_name = "BME-Bench"`, `category = "T05_CSB"`, `gpus = 1`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 900.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Hybrid Bioinformatics System**: Genuine 3-stage compiled Rust (`longread_ec`, pure-`std`, zero external crates) + PyTorch-CUDA (`gpu_infer/infer.py`) long-read haplotype/paralog error-correction engine executing 2-bit sequence packing, extended CIGAR & asymmetric PAF normalization, canonical homopolymer/repeat indel left-alignment, window-sliced `> 30 bp` structural indel filtering, strand-aware base/quality pileup NPY generation, deterministic GPU multi-window multi-ploidy (`K ∈ {1..4}`) chimeric-overlap phasing + strand-deconfounded informative-site inference, and Rust consensus/dropout fragment splitting.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, builds `/workspace/engine` offline (`cargo build --release --offline`), and runs 100% offline deterministically.
  - `environment/docker-compose.yaml` matches the authorized single-container NVIDIA GPU reservation template.
  - Resource usage well within limits: Oracle `peak_vram_mb = 54.58 MiB` (`<= 2048 MiB`), `peak_rss_mb = 1833.32 MiB` (`<= 3072 MiB`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit

- **Non-Trivial & No Recipe Leakage**: `CONTRACT.md` specifies exact I/O schemas, alignment normalization rules, evaluation formulas, and Dual-Lock thresholds without leaking closed-form Stage 2 phasing/HMM/variational-EM recipes.
- **Zero Oracle Cheating**: `solution/solve.sh` contains zero references to `/tests/`, verifier scripts, or `/logs/verifier`.
- **Verified Wrong-Control Receipts** (`authoring/.../b-controls/logs_*`):
  - `logs_nop`: `reward = 0.0` (`5/23`, failed 6 families)
  - `logs_bypass` (`standalone-bypass`): `reward = 0.0` (`4/23`, failed 6 families incl. `F1_system_integrity`)
  - `logs_decoupled`: `reward = 0.0` (`9/23`, failed 5 families)
  - `logs_strong` (`strong-diploid-em`, fixed Rust + GPU diploid EM + raw strand filter): `reward = 0.0` (`14/23`, failed 5 families: `F3, F4, F5, F6, F7`)
  - `logs_global_multik` (fixed Rust + GPU global multi-K `K=1..4` BIC EM + global strand filtering): `reward = 0.0` (`17/23`, failed 4 families: `F4, F5, F6, F7`)
- **Fair Headroom**: Every continuous Dual-Lock metric has `>= 52.3%` error-space headroom (`info_f1` worst-case `0.9785` vs `0.9550`, pooled `0.9914` vs `0.9770`; `err_per_10kbp` `0.2618` vs `5.40`; `hap_site_err` `0.000118` vs `0.0036`; `switch_err` `0.0000` vs `0.0019`), and `6.10×` verifier timeout headroom (`147.5 s` vs `900 s`). Zero flaky timing microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Receipts inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Freshness**: Newest file in `tasks/bme-163-nature-telomere-to-telomere-assemb/` is `2026-12-30 11:44:31 +08`, strictly preceding Harbor `oracle` (`11:57:29 +08`) and Harbor `nop` (`11:59:34 +08`).
- **Harbor `oracle`** (`bme-163-nature-telomere-to-telomere-assemb-oracle/bme-163-nature-telomere-to-telom__gvgXENh`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `23/23` checks passed across all 7 families (`F1`–`F7`), `batch_elapsed_sec = 47.044s`, `peak_vram_mb = 54.581`, `peak_rss_mb = 1833.32`.
- **Harbor `nop`** (`bme-163-nature-telomere-to-telomere-assemb-nop/bme-163-nature-telomere-to-telom__6vJhdwM`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `5/23` passed, `18/23` failed across 6 families (`F1, F3, F4, F5, F6, F7`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **`probe_extract_left_align` (`tests/run_verifier.py` L361–426) vs `CONTRACT.md` §3.4 & §4.1**:
   - Constructs `C` + `AAAAAAA` + `G` (pos 1000..1006) with right-aligned `1D` at 1006 and `A` + `CCCCCC` + `T` (pos 2000..2005) with right-aligned `1I` at 2006 on both `+` and `-` strands. Verifies deletion shifts to `tpos=1000` (`*`/`#`) and insertion shifts to `(1999, 1)` (`C`/`c`). Exact match to §3.4 left-alignment equations and §4.1 `(tpos, ins)` row conventions.
2. **`probe_extract_sv_and_max_overlaps` (`tests/run_verifier.py` L429–522) vs `CONTRACT.md` §3.5**:
   - Verifies per-window sliced `> 30 bp` filtering: `35D` in w0 dropped only from w0, `35I` in w1 dropped only from w1, `30D` kept in both (`30` not `> 30`), `40D` straddling `4096` (20+20 bp) kept in both, and `n_alns = 46` retained under `--max-overlaps 96` (>30). Exact match to §3.5.
3. **Banded Levenshtein, `info_f1` & Dual-Lock Thresholds (`tests/band_align.c`, `tests/eval_metrics.py`) vs `CONTRACT.md` §7.1–7.2**:
   - `band_align.c` enforces exact unit-cost banded Levenshtein with initial half-bandwidth `abs(n - m) + 180`, tie-break priority `diag -> del (up) -> ins (left)`, and `ref_qs[a]..ref_qe[b-1]` capturing strictly interior insertions.
   - `eval_metrics.py` matches §7.1–7.2 verbatim: `>= 12 bp` interior window margin for `expected_E`, boundary variants excluded from FP, nearest-even rounding (`round(x, 4)` / `round(x, 6)`), `K=1` `fp_per_10kbp <= 2.0`, and identical `LOCK1_THRESHOLDS` and `LOCK2_CEILINGS`.

---

## 7. Final Decision

All mandatory Iron Law, Real-BME-Systems, Anonymity, Fairness, Wrong-Control, and Harbor 0.28.0 receipt checks pass with **0 defects** and **score 96/100**. Approved as **`ready_for_luna`**.
