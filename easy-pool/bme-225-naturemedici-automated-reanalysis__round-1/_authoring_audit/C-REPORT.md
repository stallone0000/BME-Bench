# Role C Independent Audit Report (Round 1) — `bme-225-naturemedici-automated-reanalysis`

**Verdict**: `ready_for_luna`  
**Score**: `97 / 100`  
**Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Upstream Repo Grounding (PASS)

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026` (*Nature Medicine*, DOI `10.1038/s41591-026-04477-5`; supplied local full text is the May 2025 medRxiv preprint, DOI `10.1101/2025.05.19.25327921`), official repo `https://github.com/populationgenomics/talos`, pinned `head_sha = 1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29`.
- **On-disk paper artifacts**:
  - `authoring/bme-225-naturemedici-automated-reanalysis/paper.pdf`: valid PDF document (v1.7, 61 pages, 1.4 MiB).
  - `authoring/bme-225-naturemedici-automated-reanalysis/paper.txt`: 97,584 bytes (`>= 14,000` chars).
- **On-disk upstream repository & `PROVENANCE.md` mapping**:
  - `authoring/bme-225-naturemedici-automated-reanalysis/upstream-repo/` resolves cleanly to exact `HEAD` `1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29`.
  - All 6 mapped source files under `src/talos/` (`run_small_filtering.py`, `vcf_streaming.py`, `unified_panelapp_parser.py`, `utils.py`, `moi_tests.py`, `validate_moi.py`) and all 11 cited upstream symbols (`label_variant`, `write_gene_rows`, `is_pathogenic`, `first_value`, `PanelApp`, `find_comp_hets`, `annotate_variant_dates_using_prior_results`, `_carry_history_forward`, `generate_summary_stats`, `_partner_passes_checks`, `comp_het_explains_disease_in_family`, `RecessiveAutosomalCH`, `apply_moi_to_variants`) verified present on disk.
- **Critical-path source integration**:
  - `environment/run_small_filtering.py` directly vendors upstream variant-classification, frequency/AC-filter, transcript/MANE selection, AlphaMissense, and high-impact consequence filters invoked by `annotate()`.
  - `environment/utils.py` directly vendors upstream `find_comp_hets` and `FamilyCheck.comp_het_explains_disease_in_family` invoked by `pipeline.py:candidates()`.
  - `tests/grader.py` enforces byte-identical `pipeline.py` (`1732` B, SHA-256 `8cc1c371...`), exact protected prefixes through `# Extension point` in `run_small_filtering.py` (`2896` B, SHA-256 `3515745b...`) and `utils.py` (`2177` B, SHA-256 `39c557d1...`), AST unshadowed core symbols, and a 30s isolated runtime spy checking exact call counts for `find_comp_hets`, `FamilyCheck`, and `annotate`, zero input mutation, zero stdout leakage, and zero cross-call state leakage. Verified Role B's `ctrl2_standalone_bypass` fails (`0.0`, 15/125, caught in `F1_integrity_and_anti_bypass`).

---

## 2. Day-1 Anonymity, Hygiene & `task.toml` Compliance (PASS)

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Zero leaks of paper title, authors, venue, DOI, arXiv/bioRxiv/medRxiv ID, or GitHub/GitLab URLs.
  - `environment/LICENSE` retains only the required MIT institutional notice (`Copyright (c) 2026 Centre for Population Genomics`), with no individual authors, repo name, paper title, or URLs.
  - All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
- **Full task directory (`tasks/bme-225-naturemedici-automated-reanalysis/`) leak scan**:
  - Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Gate (PASS)

- **Docker setup**: `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically on CPU (`gpus = 0`, no `docker-compose.yaml` needed).
- **Authentic biomedical computation**: Extends vendored rare-disease genomic reanalysis annotation and recessive compound-het segregation (`talos`) across three tightly coupled real-systems components:
  1. Longitudinal multi-wave compound-het release tracking (`releases`) with per-pair/per-endpoint bitmask & star-maximum memory across panel approval gaps and evidence upgrades.
  2. Exact treewidth-bounded Bayesian inference (`estimate`) over autosomal blocks (2–56 sites, overlap `<= 6`) combining de novo rates, parental/sibling read likelihoods, phase sets, short proband fragments, multi-sample (`P`/`M`/`F`/`S`) switching long molecules, and global sibling haplotype sharing `(s_M, s_F)`.
  3. Capacity-constrained follow-up assay scheduling (`dispatch`) solving maximum-weight vertex-disjoint matching with ticket aging (`t - f + 1`), reviewed pathogenic weighting, binary64 uncertainty weighting, exact lexicographic tie-breaking, and delayed `+12`-trial read updates at wave `r + 2`.
- **Resource envelope**: Peak RSS `268.62 MiB` (`<= 3 GiB`), max batch response `2,044,269` bytes (`< 32,000,000`), combined driver wall time `72.346 s` (`<= 480 s`), total verifier wall time `83.695 s` (`7.17×` below `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No algorithm leakage**: `environment/CONTRACT.md` specifies the complete generative likelihoods, schema, invariants, dispatch policy, and loss ceilings without disclosing DP/transfer-matrix/treewidth algorithms.
- **100% contract fairness**: Every tested rule—0-based indexing, `[0,1]` no-tolerance range & non-boolean check, `1e-7` Fréchet/verified-origin/opposite-phase tolerances, `1e-5` exact posterior tolerance on `U <= 6`, `floor(1000*q + 0.5)` integer priority formula, consecutive-group ticket rules, `q >= 0.60` acceptance threshold, and all 25 ceilings—is explicitly stated in `CONTRACT.md` and `instruction.md`.
- **Oracle headroom (`>= 15%` required)**: Confirmed across all 25 continuous SLAs from `results.json`, ranging from **`+17.32%`** (`D.missed`: `0.053413 <= 0.0646`) to **`+35.9%`** (`A.spurious`: `0.026777 <= 0.0418`), with key binding margins in the `17%–24%` band (`D.origin +18.8%`, `D.spurious +18.9%`, `A.origin +19.8%`, `D.review +23.3%`, `Pooled.origin +24.0%`).
- **Non-trivial baseline & Round-0 regression failure (verified directly from `b-controls/r1/logs_*/results.json`)**:
  - `ctrl1_nop`: **`0.0`** (`6/105`, fails 8/8 families)
  - `ctrl2_standalone_bypass`: **`0.0`** (`15/125`, fails 8/8 families including `F1_integrity_and_anti_bypass`)
  - `ctrl3_decoupled_naive`: **`0.0`** (`47/125`, fails 6/8 families and all 25/25 cohort & pooled ceilings)
  - `ctrl4_r0_winning_strategy` (archived Round-0 winning strategy): **`0.0`** (`21/125`, fails 7/8 families including `F2`, `F3`, `F4` and 23/25 ceilings across Cohorts A, B, C, D & Pooled)
  - `ctrl5_strong_p_mols_only` (exact releases + dispatch + exact DP with `P`-only switching molecules): **`0.0`** (`98/125`, fails `F3` exact posterior 30/56 and Cohort A Origin ceiling)
  - `ctrl6_strong_rigid_mols` (exact releases + dispatch + exact DP treating `P`/`M`/`F`/`S` molecules as rigid `switch=0.001`): **`0.0`** (`99/125`, fails `F3` exact posterior 30/56)
  - `ctrl0_independent_exact` (Role B's blind independent solver): **`1.0`** (`125/125`, 0 failures, matches Harbor `oracle` on all 25 SLAs)
- **Solution integrity (`solution/`)**: `solve.sh` compiles `phase.cpp` to `phase.so` and appends `history.py` and `kernel.py` strictly below `# Extension point` with zero `/tests/` access or prefix tampering.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Needed)

All task files in `tasks/bme-225-naturemedici-automated-reanalysis/` have latest modification timestamp `2026-12-30 21:15:08`, strictly preceding both native Harbor runs:

| Harbor Run | Artifact Directory | `reward.txt` | `exception_info` | `results.json` Checks | Verifier Wall Time |
|---|---|---:|---|---:|---:|
| **`oracle`** | `synth/b-verify-jobs/bme-225-naturemedici-automated-reanalysis-oracle/bme-225-naturemedici-automated-r__X5D87cT` (`21:24:16`–`21:25:54`) | **`1.0`** | `null` | **`125 / 125` passed** (all 8 families, 6,600 families × 4 waves) | `83.695 s` |
| **`nop`** | `synth/b-verify-jobs/bme-225-naturemedici-automated-reanalysis-nop/bme-225-naturemedici-automated-r__HLY7yNh` (`21:26:02`–`21:26:21`) | **`0.0`** | `null` | **`6 / 105` passed** (`99` failed with `NotImplementedError`) | `4.329 s` |

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Non-propagation of confirmations in `partners` (`F2`: `f2_partners_phase_and_nonprop_confirm`)**: Verified `ref_candidates` excludes `(0, 1)` (same phase set & side) and `(0, 3)` (both directly confirmed `M`) while retaining `(1, 3)` and `(2, 4)` because confirmations are not propagated through phase sets during partner enumeration, matching `CONTRACT.md` exactly.
2. **Dispatch non-greedy matching & ticket aging (`F4`: `f4_nongreedy_matching_and_tiebreak`, `f4_ticket_gap_le2_vs_gt2_and_t3_expiry`)**: Verified `ref_dispatch` selects `[[0, 1], [2, 3]]` (total weight `4W`, beating greedy `[[1, 2]]` at `3W` and lexicographically beating tied `[[0, 2], [1, 3]]`) and selects `[[0, 4]]` on the ticket-gap test (`events=[0, 2, 3]`, consecutive gap `<= 2` across `green=False` wave 1 giving `f=0`, `wait=4`, `b=2`, priority `12W`, while `(2, 3)` expires at `t - 3`).
3. **Exact posterior & exhaustive cohort structural invariants (`F3` & `F5–F8`)**: Verified `implied_confirmed_origins` agrees with `brute_force_estimate` to `< 1e-12` on `f3_phase_confirm_propagation`, and audited all 6,600 generated families across Cohorts A–D (`1,650 × 4`): all strictly satisfy `2 <= N <= 56` (`16..56`), `max_overlap <= 6` (exact max `6`), phase/fragment spans `<= 6`, `dn in [0, 0.2]`, `junk/flip/switch in [0, 0.5)`, `first_switch == 0.0`, and post-follow-up depth `<= 250` (max `27`).

---

## Decision

All mandatory Role C gates pass with zero defects. Approved as **`ready_for_luna`** (`score = 97`).
