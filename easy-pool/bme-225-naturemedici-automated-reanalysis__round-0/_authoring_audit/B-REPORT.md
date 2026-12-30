# Role B Blind Independent Verification Report — `bme-225-naturemedici-automated-reanalysis`

**Verdict**: `ready_for_c` — All prior oracle defects have been resolved, all 9 public files match `PUBLIC-HANDOFF.md`, our blind independent exact reference passes `82/82` (`reward = 1.0`), all **6 wrong controls** (including two strong competent 2-stage baselines and a joint spanning-tree baseline) fail with `reward = 0.0`, and native Harbor 0.28.0 passes the full double baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) with `19.5%–20.6%` pooled headroom and `18.2%–22.5%` max-cohort headroom across all 5 metrics.

---

## 1. Pre-Check: Anonymity, Environment Integrity & Real-BME-Systems Authenticity

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, and `environment/**` (0 forbidden paper-title/author/venue/DOI/arXiv/GitHub/local-username/hostname/shared-path/mirror matches; `environment/LICENSE` retains only the required institutional copyright notice).
- **SHA-256 Verification**: All 9 files in `environment/`, `instruction.md`, and `task.toml` match `PUBLIC-HANDOFF.md` byte-for-byte. Zero symlinks, archives, or binary assets present.
- **Docker Base Image & User**: `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` with default root user (`PYTHONDONTWRITEBYTECODE=1`).
- **Real-BME-Systems Authenticity**: **PASS**. Preserves real upstream rare-disease automated reanalysis filtering and compound-het pairing code (`run_small_filtering.py`, `utils.py`: `clinvar_category_flags`, `consequences_for_gene`, `category_alphamissense`, `category_high_impact`, `find_comp_hets`, `FamilyCheck`) and requires (1) an exact causal longitudinal evidence-update state machine (`releases`) and (2) exact joint Bayesian pedigree + noisy multi-site read-backed phasing + block-level sibling transmission inference (`estimate`) across 2–56 variant gene blocks.
- **Contract Audit**: `environment/CONTRACT.md` (1,760 blocks/cohort across 10 cohorts = 17,600 blocks) is internally consistent, unambiguous, and mathematically well-posed; the asymmetric 3:2 review cost aligns identically with the `q >= 0.60` acceptance threshold and proper Brier scoring rules.

---

## 2. Independent Hidden Verifier Design (`tasks/bme-225-naturemedici-automated-reanalysis/tests/`)

- **`tests/test.sh`**: Main-container Harbor 0.28.0 verifier entry point (`chmod +x`), enforces 2-core thread limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), cleans up temp files via `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/timeout.
- **`tests/workloads.py`** & **`tests/verify_b.py`**: Freshly generates and evaluates **13 distinct verification families (82 mandatory checks total)** via `python3 -B pipeline.py` using file-backed stdin/stdout + `os.wait4` kernel peak RSS tracking (`<= 3 GiB`), byte-size limit (`< 32,000,000` bytes), and cumulative 10-cohort deadline (`<= 540 s`):
  1. **`integrity_and_antibypass` (2 checks)**: Byte-identical `pipeline.py` SHA-256, byte-identical prefixes through `# Extension point` in `run_small_filtering.py` and `utils.py`, runtime anti-shadowing check ensuring all upstream functions remain defined above `# Extension point`, runtime call-count verification of `utils.find_comp_hets` and `run_small_filtering.annotate`, and input-dictionary immutability check.
  2. **`boundary_and_longitudinal_invariants` (12 checks)**: Deterministic 11-block probe batch + paired zero-lookahead causality check covering `N=2` and `N=56` extremes, empty `pairs=[]`, zero-depth analytic posteriors (`dn=0` and `dn=0.2` within `1e-4`), confirmed M/F + phase-set origin propagation (within `1e-7`), verified opposite-side trans (`p=1`) and cis/common-parent partner exclusions, exhaustive 5-round longitudinal history rules (unapproved rounds, non-qualifying rounds, loss/reinstatement, approval gaps, text-only changes, stars without bit 4, simultaneous gains, per-pair independent history, filter boundary thresholds & 0-star Pathogenic bypass), and realistic clinical high-depth numerical stability (`depth=250`).
  3. **10 Distinct Hidden Clinical/Physical Regimes (`cohort_0`..`cohort_9`, 1,760 independent synthetic blocks each = 17,600 blocks, 60 checks)**:
     - `C0_sparse_parent_bridge`: Sparse parental reads requiring multi-hop 3–7 site fragment bridging.
     - `C1_high_noise_fragments`: Heavy fragment junk (`0.195–0.445`) and per-call flip errors (`0.056–0.210`).
     - `C2_sibling_marker_coupling`: Very sparse parental coverage at candidate sites (`91%` missing) with informative sibling reads across flanking filtered genetic markers (`N=22..48`) anchoring global $(S_M, S_F)$ and feeding back into `origin` and `q`.
     - `C3_elevated_denovo_unaffected`: High de novo rates (`0.14–0.20`) with mostly unaffected siblings (`90%`), stressing exact $(S_M, S_F, D_i, D_j)$ concordance coupling.
     - `C4_affected_sib_segregation`: Affected-sibling (`88%`) recessive segregation under sparse parental reads and moderate-to-high de novo rates.
     - `C5_long_block_distant_pairs`: Large blocks (`N=30..56`) with distant candidate pairs bridged by chains of overlapping fragments and phase sets.
     - `C6_allelic_bias_high_error`: Severe allelic bias (`0.18–0.82`) and elevated sequencing error (`0.04–0.15`).
     - `C7_phase_set_confirmation`: Dense multi-site phase sets (span up to 6) + confirmation propagation.
     - `C8_longitudinal_reanalysis`: 4–5 round longitudinal update trajectories combined with uncertain phasing.
     - `C9_coupled_multi_mechanism`: All mechanisms simultaneously active (`N=20..56`, high `dn`, allelic bias/error, noisy fragments, phase sets, flanking sibling markers).
  4. **`pooled_sla_and_resources` (8 checks)**: All 5 pooled ceilings, cumulative cohort runtime (`<= 540 s`), peak RSS (`<= 3 GiB`), and max response size (`< 32,000,000` bytes).

---

## 3. Discrimination Control Matrix & Harbor 0.28.0 Double Baseline

All private wrong-control scripts reside in `authoring/bme-225-naturemedici-automated-reanalysis/b-controls/` and were executed against the frozen `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread BLAS/OMP/Torch limits).

### 3.1 Summary Control & Baseline Matrix

| Candidate / Control | Pass / Total | Fail | Reward | Cohort Sec | Peak RSS (MiB) | Key Failure Modes |
|---|---:|---:|---:|---:|---:|---|
| **Harbor 0.28.0 `oracle` (Role A `solution/`)** | **82 / 82** | **0** | **1.0** | **20.46 s** | **404.4** | None (`57.09 s` total verify wall time; `10.5×` timeout margin; `0` Harbor exceptions) |
| **Independent Exact Reference (Role B)** | **82 / 82** | **0** | **1.0** | **47.98 s** | **404.6** | None (matches Harbor `oracle` to 5 decimal places on all 5 pooled & max-cohort metrics) |
| **Harbor 0.28.0 `nop`** | 4 / 31 | 27 | **0.0** | 3.93 s | 393.1 | `NotImplementedError`, `0` Harbor exceptions |
| **Control 1: `nop` (starter workspace)** | 4 / 31 | 27 | **0.0** | 3.17 s | 393.1 | `NotImplementedError` on probes & all 10 cohorts |
| **Control 2: `standalone-bypass`** | 14 / 32 | 18 | **0.0** | 43.81 s | 404.6 | Caught by `antibypass_upstream_and_immutability` (shadowed `find_comp_hets`) & partner-exclusion probes |
| **Control 3: `decoupled-static`** | 27 / 82 | 55 | **0.0** | 15.27 s | 402.2 | Fails all 5 pooled SLAs & all 5 max-cohort SLAs (`-143.7%` to `-382.4%`) |
| **Control 4: `strong-competent-2stage`** (exact `releases` + exact width-6 phasing + stage-2 sibling) | 75 / 82 | 7 | **0.0** | 36.19 s | 404.4 | Fails all 5 pooled SLAs, 1 cohort SLA (`spurious_trans`), and `probe_min_n2_zero_reads_affected_dn02` |
| **Control 5: `strong-competent-2stage-dn`** (exact `releases` + exact width-6 phasing + stage-2 sibling + exact de-novo-aware `q`; passes 100% of probes) | 76 / 82 | 6 | **0.0** | 36.38 s | 404.8 | Fails **all 5 pooled SLAs** (`origin -5.1%`, `spurious_trans -2.8%`, `missed_trans -3.0%`, `segregation -4.2%`, `review_cost -3.8%`) + 1 cohort SLA (`spurious_trans -1.5%`) |
| **Control 6: `strong-competent-spanning-tree`** (exact `releases` + exact joint 4-state $(S_M, S_F)$ + exact spanning-tree pairwise BP) | 46 / 82 | 36 | **0.0** | 35.99 s | 404.4 | Fails all 5 pooled SLAs & all 5 max-cohort SLAs (`-24.6%` to `-75.4%`) |

### 3.2 Exact Quantitative SLA & Headroom Table (17,600 Hidden Blocks Across 10 Cohorts)

| Metric | Contract Ceiling (Pooled / Max-Cohort) | Harbor `oracle` (Headroom) | Independent Exact Ref (Role B) | Control 5 (`strong-2stage-dn`) | Control 6 (`strong-tree`) | Control 3 (`decoupled-static`) |
|---|---:|---:|---:|---:|---:|---:|
| **Origin MSE** | `0.0375` / `0.0545` | `0.02979` (**`+20.6%`**) / `0.04226` (**`+22.5%`**) | `0.02979` / `0.04226` | **`0.03941` (`-5.1%`)** / `0.05425` (`+0.5%`) | **`0.06577` (`-75.4%`) / `0.08454` (`-55.1%`)** | **`0.18089` (`-382.4%`) / `0.19799` (`-263.3%`)** |
| **Spurious Trans** | `0.0620` / `0.0840` | `0.04970` (**`+19.8%`**) / `0.06720` (**`+20.0%`**) | `0.04970` / `0.06720` | **`0.06373` (`-2.8%`) / `0.08530` (`-1.5%`)** | **`0.10325` (`-66.5%`) / `0.12448` (`-48.2%`)** | **`0.23223` (`-274.6%`) / `0.24455` (`-191.1%`)** |
| **Missed Trans** | `0.0610` / `0.0830` | `0.04907` (**`+19.6%`**) / `0.06518` (**`+21.5%`**) | `0.04907` / `0.06518` | **`0.06285` (`-3.0%`)** / `0.08004` (`+3.6%`) | **`0.10079` (`-65.2%`) / `0.11955` (`-44.0%`)** | **`0.22597` (`-270.4%`) / `0.24409` (`-194.1%`)** |
| **Family Segregation** | `0.0480` / `0.0865` | `0.03865` (**`+19.5%`**) / `0.07076` (**`+18.2%`**) | `0.03865` / `0.07076` | **`0.05003` (`-4.2%`)** / `0.07692` (`+11.1%`) | **`0.06598` (`-37.5%`) / `0.10780` (`-24.6%`)** | **`0.17236` (`-259.1%`) / `0.21076` (`-143.7%`)** |
| **Review Cost** | `0.1610` / `0.2890` | `0.12862` (**`+20.1%`**) / `0.23504` (**`+18.7%`**) | `0.12862` / `0.23504` | **`0.16715` (`-3.8%`)** / `0.25992` (`+10.1%`) | **`0.22447` (`-39.4%`) / `0.36677` (`-26.9%`)** | **`0.53931` (`-235.0%`) / `0.72302` (`-150.2%`)** |

### 3.3 Harbor 0.28.0 Runtime, Budget & Hygiene Checks

- **Harbor `oracle`**: `reward.txt == 1.0`, `82/82` passed, `0` Harbor exceptions, verifier wall time `57.09 s` (`20.46 s` cumulative cohort execution vs `540 s` limit; `verifier.timeout_sec = 600.0` is `10.5×` oracle verify time), peak RSS `414,060 KiB` (`404.4 MiB <= 3 GiB`), max batch response `2,625,881 bytes` (`< 32,000,000 bytes`).
- **Harbor `nop`**: `reward.txt == 0.0`, `4/31` passed (`27` failed), `0` Harbor exceptions, verifier wall time `40.43 s`.
- **Docker & Workspace Hygiene**: Manual verification image `bmebench-b-bme-225-naturemedici-automated-reanalysis:verify` removed, zero orphaned containers, zero stray/control files inside `tasks/bme-225-naturemedici-automated-reanalysis/`.
