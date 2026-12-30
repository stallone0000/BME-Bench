# Role C Independent Audit Report — `bme-225-naturemedici-automated-reanalysis`

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Upstream Repo Grounding (PASS)

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026` (*Nature Medicine*, DOI `10.1038/s41591-026-04477-5`; supplied local preprint posted 21 May 2025, DOI `10.1101/2025.05.19.25327921`), official repo `https://github.com/populationgenomics/talos`, pinned `head_sha = 1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29`.
- **On-disk paper artifacts**:
  - `authoring/bme-225-naturemedici-automated-reanalysis/paper.pdf`: valid PDF 1.7, 61 pages.
  - `authoring/bme-225-naturemedici-automated-reanalysis/paper.txt`: 97,584 bytes (`>= 14,000` chars), 2,090 lines; Code Availability (lines 1334–1336) explicitly identifies `https://github.com/populationgenomics/talos`.
- **On-disk upstream repository**:
  - `authoring/bme-225-naturemedici-automated-reanalysis/upstream-repo/` verified at exact `HEAD` `1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29`.
  - Verified presence of upstream source files mapped in `PROVENANCE.md` under `src/talos/`: `run_small_filtering.py` (`label_variant`), `vcf_streaming.py` (`is_pathogenic`, `first_value`), `utils.py` (`find_comp_hets`, `annotate_variant_dates_using_prior_results`), `moi_tests.py` (`comp_het_explains_disease_in_family`), and `validate_moi.py`.
- **Critical-path source integration**:
  - `environment/run_small_filtering.py` directly vendors upstream variant-classification, frequency-filter, transcript-filtering, AlphaMissense, and high-impact helpers called by `annotate()`.
  - `environment/utils.py` directly vendors upstream `find_comp_hets` and `FamilyCheck.comp_het_explains_disease_in_family` called by `pipeline.py:candidates()`.
  - `tests/verify_b.py` enforces byte-identical `pipeline.py` SHA-256 (`458ebae7...`), byte-identical prefixes through `# Extension point` in `run_small_filtering.py` and `utils.py`, runtime anti-shadowing (`co_firstlineno < marker_line`), and runtime call-count verification of `utils.find_comp_hets` and `run_small_filtering.annotate`. Role B's `standalone-bypass` control is caught and fails (`0.0`, 14/32).

---

## 2. Day-1 Anonymity, Hygiene & `task.toml` Compliance (PASS)

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Zero leaks of paper title, authors, venue, DOI, arXiv/bioRxiv/medRxiv ID, or GitHub/GitLab URLs.
  - `environment/LICENSE` retains only the required MIT institutional copyright notice (`Copyright (c) 2026 Centre for Population Genomics`), with no individual authors, repo names, paper citations, or URLs.
  - All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. Zero stray files or symlinks inside `tasks/bme-225-naturemedici-automated-reanalysis/`.
- **Full task directory local/mirror leak check**:
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Check (PASS)

- **Docker setup**: `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU (`gpus = 0`), with no `docker-compose.yaml` required.
- **Authentic biomedical computation**: Combines vendored rare-disease genomic reanalysis annotation and recessive compound-het pairing (`talos`) with (1) an exact causal longitudinal pair-level evidence-update state machine across chronological clinical panel/ClinVar snapshots (`releases`), and (2) exact joint Bayesian Mendelian pedigree, de novo mutation, noisy multi-site read-backed fragment phasing (span `<= 6`), and block-level sibling transmission $(S_M, S_F)$ segregation inference (`estimate`) over 2–56 variant autosomal gene blocks. Not a generic black-box ML wrapper or toy JSONL puzzle.
- **Resource envelope**: Peak RSS `414,060 KiB` (`404.4 MiB <= 3 GiB`), max batch response `2,625,881 bytes` (`< 32,000,000 bytes`), cumulative 10-cohort runtime `20.46 s` (`<= 540 s`), total verifier wall time `57.09 s` (`10.5×` below `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No algorithm leakage**: `environment/CONTRACT.md` specifies the exact generative model, schema, hard invariants, update rules, and scoring limits without leaking any DP/transfer-matrix/treewidth algorithmic recipe.
- **100% contract fairness**: Every tested constraint, 0-based index convention, `[0,1]` no-tolerance range & non-boolean requirement, `1e-7` Fréchet/verified-origin/opposite-phase consistency tolerance, `1e-4` zero-read analytic tolerance, longitudinal update rule, metric formula, `q >= 0.60` acceptance threshold (exact Bayes-optimal boundary for 3:2 false-accept/false-reject cost), and pooled + max-cohort ceiling is explicitly stated in `CONTRACT.md` + `instruction.md` + starter code.
- **Oracle headroom (`>= 15%` required)**:
  - `origin`: pooled `0.02979 / 0.0375` (`+20.6%`), max-cohort `0.04226 / 0.0545` (`+22.5%`)
  - `spurious_trans`: pooled `0.04970 / 0.0620` (`+19.8%`), max-cohort `0.06720 / 0.0840` (`+20.0%`)
  - `missed_trans`: pooled `0.04907 / 0.0610` (`+19.6%`), max-cohort `0.06518 / 0.0830` (`+21.5%`)
  - `segregation`: pooled `0.03865 / 0.0480` (`+19.5%`), max-cohort `0.07076 / 0.0865` (`+18.2%`)
  - `review_cost`: pooled `0.12862 / 0.1610` (`+20.1%`), max-cohort `0.23504 / 0.2890` (`+18.7%`)
- **Non-trivial baseline failure (verified in `b-controls/summary.json` & `B-REPORT.md`)**:
  - `nop`: `0.0` (`4/31`)
  - `standalone-bypass`: `0.0` (`14/32`)
  - `decoupled-static`: `0.0` (`27/82`; fails all 5 pooled & all 5 max-cohort SLAs across all 10 cohorts)
  - `strong-competent-2stage`: `0.0` (`75/82`)
  - `strong-competent-2stage-dn` (exact `releases`, exact width-6 phasing, de-novo-aware stage-2 sibling, passes 100% of probes): `0.0` (`76/82`; fails all 5 pooled SLAs by `-2.8%` to `-5.1%` and `spurious_trans` cohort SLA)
  - `strong-competent-spanning-tree` (exact `releases`, exact 4-state $(S_M, S_F)$ + pairwise spanning-tree BP): `0.0` (`46/82`; fails all 5 pooled & all 5 max-cohort SLAs across regimes)
  - Independent Role B exact reference passes `82/82` (`1.0`), matching Harbor `oracle` to 5 decimal places on all 5 metrics.
- **Solution integrity (`solution/`)**: `solve.sh` compiles `phase.cpp` to `phase.so` and appends `history.py` / `emission.py` + `kernel.py` strictly below `# Extension point` without touching protected prefixes or referencing `/tests/`.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Needed)

Both Harbor runs executed after the latest modification timestamp (`19:45:44`) across all files in `tasks/bme-225-naturemedici-automated-reanalysis/`:

| Harbor Run | Artifact Directory | `reward.txt` | `exception_info` | `results.json` Checks | Verifier Wall Time |
|---|---|---:|---|---:|---:|
| **`oracle`** | `synth/b-verify-jobs/bme-225-naturemedici-automated-reanalysis-oracle/bme-225-naturemedici-automated-r__KMAY7Sp` | **`1.0`** | `null` | **`82 / 82` passed** (13 families, 17,600 blocks) | `57.09 s` |
| **`nop`** | `synth/b-verify-jobs/bme-225-naturemedici-automated-reanalysis-nop/bme-225-naturemedici-automated-r__nQwhgai` | **`0.0`** | `null` | **`4 / 31` passed** (`27` failed with `NotImplementedError`) | `40.43 s` |

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Analytic zero-read 2-site probes (`workloads.py` Probes 2 & 3)**: Under independent uniform maternal/paternal origins, $p = 0.5$; under trans, sibling carries both ALTs with probability $\tfrac{1}{4}(1-\text{dn}_0)(1-\text{dn}_1)$, yielding $q = 0.5 \times 0.25 \times 0.8^2 = 0.08$ (`affected=True, dn=0.2`) and $q = 0.5 \times (1 - 0.25) = 0.375$ (`affected=False, dn=0.0`). Both match `CONTRACT.md` exactly.
2. **Phase-set origin propagation & consistency checks (`verify_b.py:verified_origins_map`, `validate_case_output`)**: Because each site carries at most one `phase` `[set_id, side]`, phase sets form disjoint site partitions; single-pass anchor propagation inside each set is exact and complete. `is_valid_prob` uses `type(x) in (int, float)` (strictly rejecting `bool`) with zero tolerance on `[0, 1]` and `1e-7` tolerance on Fréchet bounds, `q <= p`, verified origins, and verified opposite-side `p = 1`.
3. **Longitudinal history & generative model alignment (`verify_b.py:ref_releases`, `workloads.py:generate_block`)**: `ref_releases` enforces per-pair, per-endpoint bitmask & bit-4-gated star-maximum memory exclusively over qualifying (`green=True`, both masks positive, bit 2 or 4 present) prior snapshots with strict zero-lookahead causality. In `generate_block`, `confirmed` availability is sampled independently of latent $Z$ and sets $D_i = 0$ only when confirmed (leaving $P(D_i=1 \mid \text{unconfirmed}) = \text{dn}_i$ unbiased), matching `CONTRACT.md` and the exact Bayesian likelihood without informative-missingness bias.

---

## Decision

All mandatory Role C gates pass with zero defects. Approved as **`ready_for_luna`** (`score = 96`).
