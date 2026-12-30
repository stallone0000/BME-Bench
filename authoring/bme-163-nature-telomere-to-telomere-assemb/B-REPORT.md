# Role B Blind Independent Grader & Verification Report — `bme-163-nature-telomere-to-telomere-assemb`

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md` were audited blindly (without inspecting `solution/`):

- **Day-1 Anonymity & Hygiene**: **PASS** (`0` hits across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper title, authors, venue, DOI/arXiv/GitHub URLs, upstream tool branding, local usernames/hostnames, `/data/shared` paths, or mirror URLs).
- **Harbor 0.28.0 Compliance**: **PASS** (`environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default root user; `environment/docker-compose.yaml` matches the authorized GPU template; `task.toml` uses `version = "1.0"`, `category = "T05_CSB"`, `gpus = 1`, `verifier.timeout_sec = 900.0`, `agent.timeout_sec = 3600.0`; no `tests/Dockerfile`).
- **Real-BME-Systems Authenticity**: **PASS** — genuine 3-stage hybrid compiled Rust (`longread_ec` pure-`std` crate with 2-bit packed sequences, CIGAR normalization/left-alignment, windowing, NPY pileup extraction, and consensus/splitting) + PyTorch-CUDA (`gpu_infer/infer.py`) long-read haplotype-aware error-correction system.
- **Public Contract Consistency (`CONTRACT.md`)**: **PASS** — all CLI interfaces, alignment normalization/deduplication rules (§3.3–3.5), tensor/file schemas (§4–5), metric definitions including exact banded Levenshtein tie-breaks and nearest-even rounding (§7.1), and Dual-Lock thresholds (§7.2) are clear, unambiguous, and aligned 1-to-1 with `tests/`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Built strictly from `CONTRACT.md` (`tests/test.sh`, `tests/run_verifier.py`, `tests/sim_bench.py`, `tests/eval_metrics.py`, `tests/band_align.c`), comprising **23 mandatory graded checks across 7 hidden families**:

| Family | Checks | What It Verifies |
| --- | --- | --- |
| `F1_system_integrity` | 7 | `probe_elf_binary` (aarch64 ELF), `probe_extract_cigar_tags` (extended `=/X`, mid-line `cg:Z:`, self/tagless/short filtering), `probe_extract_asym_paf` (asymmetric `qname`-as-target `+`/`-` strands & first-wins dedup), `probe_extract_left_align` (`fix_cigar` on `AAAAAAA` del & `CCCCCC` ins across `+`/`-` strands), `probe_extract_sv_and_max_overlaps` (per-window sliced `>30 bp` del/ins filter, `30 bp` retained, `20+20 bp` boundary-straddling del retained, `n_alns=46 > 30`), `probe_standalone_consensus_gpu_cli` (Stage 1 -> `python3 -m gpu_infer.infer` CLI -> Stage 3 consensus, CUDA telemetry, tensor schemas, exact `:0/:1` split, edge trim, description preservation, empty read omission, `A < C` deterministic tie-break), `probe_antibypass_stage3_replay` (Stage 3 Rust replay on `R01` `features+preds` matches `run_pipeline.py` byte-for-byte). |
| `F2_determinism_and_resources` | 2 | `probe_determinism` (byte-identical FASTA & info TSV across consecutive batch vs single runs on `R06`), `probe_gpu_and_memory_budget` (`cuda_available=true`, `device_used="cuda:0"`, `0 < peak_vram_mb <= 2048 MiB`, `peak_rss_mb <= 3072 MiB`). |
| `F3_ploidy_and_paralogs` | 4 | `R01_diploid_balanced` (`K=2`, 50:50), `R02_diploid_minority_18` (`K=2`, 82:18), `R03_triploid_paralog_skew` (`K=3`, 52:30:18), `R04_tetraploid_paralog_17` (`K=4`, 38:26:19:17, 64 PSVs, 76 reads). |
| `F4_strand_bias_and_homopolymers` | 3 | `R05_haploid_strand_hotspots` (`K=1`, 73:27 strand skew, 24 hotspots @ 80% + 36 homopolymers @ 80% vs 16%), `R06_coupled_hap_strand_skew` (`K=2`, hap0 80% `+` / hap1 80% `-` + 20 hotspots), `R07_homopolymer_revshift_indels` (`K=2`, 70:30 strand skew, 42 homopolymers, rev-strand right-aligned indels, 10 short indels, 8 hp length variants). |
| `F5_chimeras_and_sparse_phasing` | 3 | `R08_sparse_interior_target_err` (`K=2`, sparse 1–2 SNP interior windows + 38% target SNP error), `R09_chimeric_late_breakpoints` (`K=2`, 46% chimeric neighbors with late breakpoints 55–76%), `R11_triploid_chimeric_sparse` (`K=3`, 48:32:20, 32% chimeras, sparse interior + 32% target SNP error, ext CIGAR, asym PAF). |
| `F6_structural_paf_and_full_stress` | 2 | `R10_extcigar_asympaf_sv_dropouts` (`K=2`, extended `=/X` CIGAR, 50% asymmetric PAF, 25% 36–44 bp SV decoys, 6 interior dropout split reads), `R12_full_stress_combined` (`K=3`, 46:34:20, coupled skew `[0.78, 0.22, 0.50]`, 28% chimeras, 25% target SNP error, hotspots, homopolymers, ext CIGAR, asym PAF, SV decoys, 4 dropout splits). |
| `F7_dual_lock_pooled_and_worst` | 2 | `lock1_pooled_thresholds` (micro-averaged across all 12 regimes), `lock2_worst_case_ceilings` (per-regime worst-case ceilings + `K=1` FP sanity `<= 2.0/10kbp`). |

---

## 3. Wrong-Control Discrimination Matrix & Harbor 0.28.0 Double Baseline

All 5 private wrong controls (`authoring/.../b-controls/`) were executed inside isolated `--rm --gpus all` Docker containers (`bmebench-b-bme-163-nature-telomere-to-telomere-assemb:verify`, deleted after verification), and native Harbor 0.28.0 `oracle` and `nop` baselines were run cleanly (`0` Harbor exceptions):

| System / Control | Passed | Reward | Failed Families | Pooled `err10k` (`<=5.40`) | Pooled `indel10k` (`<=5.25`) | Pooled `hapErr` (`<=0.0036`) | Pooled `swErr` (`<=0.0019`) | Pooled `infoF1` (`>=0.9770`) | Worst `hapErr` (`<=0.0230`) | Worst `swErr` (`<=0.0080`) | Worst `infoF1` (`>=0.9550`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Control 1: `nop` (Docker & Harbor)** | `5 / 23` | **`0.0`** | 6 (`F1,F3,F4,F5,F6,F7`) | `8.8225` | `6.5045` | `0.054810` | `0.004166` | `0.189560` | `0.254958` | `0.024955` | `0.000000` |
| **Control 2: `standalone-bypass`** | `4 / 23` | **`0.0`** | 6 (`F1,F3,F4,F5,F6,F7`) | `516.9204` | `448.0217` | `0.162420` | `0.108812` | `0.000000` | `0.372414` | `0.585831` | `0.000000` |
| **Control 3: `decoupled-naive`** | `9 / 23` | **`0.0`** | 5 (`F3,F4,F5,F6,F7`) | `15.9878` | `7.6235` | `0.420798` | `0.098206` | `0.625293` | `0.532847` | `0.347826` | `0.012232` |
| **Control 4: `strong-diploid-em`** | `14 / 23` | **`0.0`** | 5 (`F3,F4,F5,F6,F7`) | `7.6968` | `5.0134` | `0.100331` | `0.052437` | `0.922962` | `0.589136` | `0.317700` | `0.000000` |
| **Control 5: `strong-global-multik`** | `17 / 23` | **`0.0`** | 4 (`F4,F5,F6,F7`) | `5.3747` | `3.7620` | `0.075661` | `0.035961` | `0.918859` | `0.621170` | `0.329819` | `0.000000` |
| **Harbor `oracle` (`solution/solve.sh`)** | **`23 / 23`** | **`1.0`** | **0** | **`0.2618`** | **`0.2435`** | **`0.000118`** | **`0.000000`** | **`0.991440`** | **`0.001153`** | **`0.000000`** | **`0.978517`** |

- **Strong-Competent-Baseline Discrimination**:
  - **Control 4** (clean fixed Rust Stage 1 + GPU single-window diploid EM + raw strand-bias filter + weighted Phred Stage 3 consensus) passed `14/23` (`F1, F2, R01, R02, R05, R07, R09`) and failed `0.0` across **5 distinct hidden families** (`F3::R03,R04`, `F4::R06`, `F5::R08,R11`, `F6::R10,R12`, `F7::lock1,lock2`).
  - **Control 5** (even stronger classical baseline: clean fixed Rust Stage 1 + global read-level Multi-K EM for `K ∈ {1,2,3,4}` with BIC & density-weighted medoids + global strand-aware filtering + strand-balanced Stage 3 consensus) passed `17/23` (`F1, F2, R01..R05, R07..R09`) yet still decisively failed `0.0` across **4 distinct hidden families** (`F4::R06`, `F5::R11`, `F6::R10,R12`, `F7::lock1,lock2`), proving that genuine joint per-window chimeric HMM phasing and cluster-conditioned strand-bias modeling are indispensable.

---

## 4. Harbor Oracle Runtime, Resources & Headroom Table

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, total job runtime `182 s`, verifier phase `147.5 s` (`verifier.timeout_sec = 900.0 s` = **`6.10× >= 4×`**), `batch_elapsed_sec = 47.04 s`, `peak_vram = 54.58 MiB` (`<= 2048 MiB`), `peak_rss = 1833.3 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, total job runtime `118 s`, verifier phase `97.9 s`, `5/23` checks passed.

| Lock / Metric | Direction | Oracle Value | Threshold | Fair Headroom (Rate / Error Space) | Status |
| --- | --- | --- | --- | --- | --- |
| Lock 1 `err_per_10kbp` | `<=` | `0.2618` | `5.40` | `95.2%` | PASS |
| Lock 1 `indel_per_10kbp` | `<=` | `0.2435` | `5.25` | `95.4%` | PASS |
| Lock 1 `hap_site_err` | `<=` | `0.000118` | `0.0036` | `96.7%` | PASS |
| Lock 1 `switch_err` | `<=` | `0.000000` | `0.0019` | `100.0%` | PASS |
| Lock 1 `info_f1` | `>=` | `0.991440` | `0.9770` | `62.8%` (`1-F1`: `0.00856` vs `0.02300`) | PASS |
| Lock 1 `base_recall` | `>=` | `1.000000` | `0.9900` | `100.0%` | PASS |
| Lock 1 `split_exact` | `>=` | `1.000000` | `0.9800` | `100.0%` | PASS |
| Lock 2 `max_err_per_10kbp` | `<=` | `0.8951` | `20.50` | `95.6%` | PASS |
| Lock 2 `max_indel_per_10kbp` | `<=` | `0.8632` | `20.30` | `95.7%` | PASS |
| Lock 2 `max_hap_site_err` | `<=` | `0.001153` | `0.0230` | `95.0%` | PASS |
| Lock 2 `max_switch_err` | `<=` | `0.000000` | `0.0080` | `100.0%` | PASS |
| Lock 2 `min_info_f1` | `>=` | `0.978517` | `0.9550` | `52.3%` (`1-F1`: `0.02148` vs `0.04500`) | PASS |
| Lock 2 `min_base_recall` | `>=` | `1.000000` | `0.9800` | `100.0%` | PASS |
| Lock 2 `min_split_exact` | `>=` | `1.000000` | `0.9000` | `100.0%` | PASS |
| `R05` `K=1` `fp_per_10kbp` | `<=` | `0.1282` | `2.00` | `93.6%` | PASS |

### Per-Regime Oracle Performance (All 12 Hidden Regimes — 12/12 PASS)

| Regime | `err10k` | `indel10k` | `hapErr` | `swErr` | `infoF1` | `recall` | `split` | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R01_diploid_balanced` | `0.03` | `0.03` | `0.0000` | `0.0000` | `0.9963` | `1.0000` | `1.0000` | PASS |
| `R02_diploid_minority_18` | `0.03` | `0.03` | `0.0000` | `0.0000` | `0.9922` | `1.0000` | `1.0000` | PASS |
| `R03_triploid_paralog_skew` | `0.08` | `0.08` | `0.0000` | `0.0000` | `0.9984` | `1.0000` | `1.0000` | PASS |
| `R04_tetraploid_paralog_17` | `0.03` | `0.03` | `0.0000` | `0.0000` | `0.9903` | `1.0000` | `1.0000` | PASS |
| `R05_haploid_strand_hotspots` | `0.77` | `0.70` | `0.0000` | `0.0000` | `N/A (0.1282 FP/10k)` | `1.0000` | `1.0000` | PASS |
| `R06_coupled_hap_strand_skew` | `0.00` | `0.00` | `0.0000` | `0.0000` | `0.9785` | `1.0000` | `1.0000` | PASS |
| `R07_homopolymer_revshift_indels` | `0.90` | `0.86` | `0.0000` | `0.0000` | `0.9903` | `1.0000` | `1.0000` | PASS |
| `R08_sparse_interior_target_err` | `0.16` | `0.16` | `0.0000` | `0.0000` | `0.9966` | `1.0000` | `1.0000` | PASS |
| `R09_chimeric_late_breakpoints` | `0.06` | `0.03` | `0.0000` | `0.0000` | `0.9956` | `1.0000` | `1.0000` | PASS |
| `R10_extcigar_asympaf_sv_dropouts` | `0.43` | `0.36` | `0.0000` | `0.0000` | `0.9873` | `1.0000` | `1.0000` | PASS |
| `R11_triploid_chimeric_sparse` | `0.00` | `0.00` | `0.0000` | `0.0000` | `0.9987` | `1.0000` | `1.0000` | PASS |
| `R12_full_stress_combined` | `0.68` | `0.65` | `0.0012` | `0.0000` | `0.9843` | `1.0000` | `1.0000` | PASS |

---

## 5. Verdict: `ready_for_c`

All 3 previously identified oracle defects have been resolved cleanly, all 23/23 hidden checks pass under native Harbor 0.28.0 `oracle` (`reward = 1.0`, `0` exceptions) with ample headroom (`>= 52%` in error space across all continuous SLAs and `6.10×` timeout margin), native Harbor `nop` fails (`reward = 0.0`), and all 5 independent wrong controls (including two strong classical GPU baselines) fail `0.0` across 4–6 hidden families. Task `bme-163-nature-telomere-to-telomere-assemb` is **ready for Role C**.
