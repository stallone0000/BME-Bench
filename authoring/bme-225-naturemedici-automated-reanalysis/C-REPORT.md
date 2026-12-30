# Role C Independent Quality, Real-BME-Systems & Anonymity Audit Report — `bme-225-naturemedici-automated-reanalysis` (Round 2)

- **Task ID**: `bme-225-naturemedici-automated-reanalysis`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, CPU offline)
- **Audited Paths**:
  - Task: `/data/shared/benchmarks/bme-bench/tasks/bme-225-naturemedici-automated-reanalysis`
  - Authoring: `/data/shared/benchmarks/bme-bench/authoring/bme-225-naturemedici-automated-reanalysis`
- **Verdict**: **`ready_for_luna`** (Score: **98 / 100**, **0** real defects)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Verification
| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (*Nature Medicine*, DOI `10.1038/s41591-026-04477-5`; local full text is May 2025 medRxiv preprint, DOI `10.1101/2025.05.19.25327921`). | PASS |
| Full-text `paper.pdf` & `paper.txt` | `paper.pdf` is a valid PDF 1.7 document (`1,400,114` bytes, `61` pages); `paper.txt` has `97,466` chars / `97,584` bytes (`>= 14,000` chars). | PASS |
| `PROVENANCE.md` mapping | Explicitly maps concrete paper figures/Methods lines (`Fig 1`, `Methods 860–989`, `989–1120`, `1037–1059`, `1158–1201`, `1229–1260`, `Results 200–354`, `Fig 2`, `Fig 4`) to pinned upstream files (`run_small_filtering.py`, `vcf_streaming.py`, `utils.py`, `moi_tests.py`, `validate_moi.py`, `unified_panelapp_parser.py`). | PASS |
| `upstream-repo/` pinned `head_sha` | Exact git HEAD verified: `1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29` (`https://github.com/populationgenomics/talos`). | PASS |
| Critical-path source integration | Vendored upstream kernels (`is_pathogenic`, `first_value`, `is_confident_benign`, `clinvar_category_flags`, `passes_population_rare`, `passes_ac_filter`, `consequences_for_gene`, `category_alphamissense`, `category_high_impact` in `run_small_filtering.py`; `find_comp_hets`, `FamilyCheck.comp_het_explains_disease_in_family` in `utils.py`) are executed on the critical path via `pipeline.py`, protected by exact SHA-256 prefix verification (`2896` B / `2177` B) and runtime monkeypatch instrumentation. `standalone_bypass` fails with `reward = 0.0` (`12/133`). | PASS |

---

## 2. Day-1 Anonymity, Hygiene & `task.toml` Verification
- **Zero provenance/host/mirror leaks**: Full recursive case-insensitive grep across `tasks/bme-225-naturemedici-automated-reanalysis/` for paper title, authors (`Welland`), venue (`Nature Medicine`, `medRxiv`), DOIs/arXiv/bioRxiv, GitHub/GitLab URLs (`populationgenomics`, `talos`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 matches**.
- **`environment/LICENSE`**: Standard MIT copyright notice retained without paper title, author names, venue, DOI, repo name, or URL.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0` (`5.62×` oracle verify time).
- **Docker hygiene**: Zero residual `bme-225` containers or temporary verify images present on host.

---

## 3. Real-BME-Systems Authenticity Gate
- **Domain authenticity**: Genuine computational systems biology / clinical rare-disease genomic reanalysis problem extending real upstream compound-heterozygote filtering and pedigree segregation code with:
  1. Longitudinal multi-wave evidence review & pair-level star/bit history state tracking (`releases`).
  2. Joint exact probabilistic graphical model inference over maternal/paternal origin, de novo mutation probability `dn`, sibling copy sharing (`sm, sf`), phase sets, short proband fragments, long template-switching `P/M/F/S` molecules with junk rates, and multiplexed sample-label HMM (`rack` 6-state permutation channel switching with `reset` and barcode `qc`), producing per-site origin, pair trans/segregation `(p, q)`, and full `2^K` joint `focus` phase law (`estimate`).
  3. Routine 2-slot maximum-weight vertex-disjoint follow-up scheduling and 3-stage contingent active linked-phase assay planning under irreversible aliquot consumption (`dispatch`).
- **Container & runtime**: `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, executes 100% offline deterministically on CPU, and stays well within resource limits (`355.2 MiB <= 3 GiB` peak RSS).
- **Oracle cleanliness**: `solution/solve.sh` compiles `phase.cpp` (`g++ -O3 -std=c++17`) and appends `history.py`/`kernel.py` strictly below `# Extension point` markers; zero `/tests/` access or shortcutting.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate
- **Non-triviality & no algorithm leak**: `CONTRACT.md` specifies the complete generative likelihoods, filtering semantics, evidence-update rules, exact scoring/dispatch objectives, tie-breakers, tolerances (`1e-7`, `1e-5`, `1e-8`), and all 30 ceilings cleanly without leaking closed-form DP/sweep-line implementation recipes.
- **Workload fairness audit**: Independently ran an invariant validator over all `87` targeted hidden audit cases (`evidence_updates`, `exact_posterior_audit`, `dispatch_routine_policy`, `dispatch_focus_3stage`, `large_block_invariants_and_stress`) plus `800` sampled scored cohort families (including worst-case `3` returned linked assays): **100% satisfy every `CONTRACT.md` input bound** (`2 <= N <= 56`, strictly increasing `pos`, `dn in [0, 0.2]`, `0 < bias, error < 1`, `depth <= 250`, phase/fragment span `<= 6`, `overlap <= 6`, `junk/flip/switch in [0, 0.5)`, `focus` length `2..6`).
- **Headroom across all 30 SLAs**: Oracle passes all `30/30` ceilings with `+16.5%` to `+55.4%` headroom relative to oracle (`(Ceil - Oracle) / Oracle`) and `+14.16%` to `+35.65%` relative to ceiling (`(Ceil - Oracle) / Ceil`; `29/30 >= +15.7%`, binding Cohort C Review `+14.16%` rel. ceiling / `+16.50%` rel. oracle).
- **Wrong-control & Round-1 regression discrimination** (verified in `b-controls/r2/summary.json` & `B-REPORT.md`):
  - `nop`: `reward = 0.0` (`7/133`, 11/12 families failed)
  - `standalone_bypass`: `reward = 0.0` (`12/133`, 11/12 families failed)
  - `decoupled_static`: `reward = 0.0` (`56/133`, 10/12 families failed)
  - `strong_competent_no_rack_hmm` (exact sweep-line HMM + exact 3-stage DP, omitting rack Markov `reset` coupling): `reward = 0.0` (`78/133`, fails all `30/30` ceilings + `9/24` exact posterior + `16/16` large stress)
  - `strong_competent_myopic_1stage` (100% exact Bayesian sweep-line HMM incl. rack HMM, 1-stage myopic focus planner): `reward = 0.0` (`107/133`, fails `5/14` 3-stage focus traps + `16/16` large stress + dispatch optimality across all 4 cohorts)
  - `r1_winner` (Round-1 winning strategy): `reward = 0.0` (`52/133`, fails 10/12 families)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
Inspected Role B's actual Harbor 0.28.0 job directories under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-225-naturemedici-automated-reanalysis-oracle/bme-225-naturemedici-automated-r__3SSxFgM`):
  - `verifier/reward.txt` = `1.0`, `result.json` `exception_info: null`, `reward_valid: true`
  - `task_checksum` = `c90ded5826e248d96398b5538cd42106a3e3a74faf9a99c24db31668d77dae28` (identical to `nop`; all task source files have mtimes strictly prior to trial start `2026-12-30T14:37:51Z`)
  - `verifier/results.json`: `133/133` passed across all 12 hidden families (`26,400` closed-loop family-waves + 87 targeted cases + 4 core integrity + 4 resource budgets)
  - Resources: verifier wall `106.819s` (`<= 600s`), driver `66.008s` (`<= 480s`), max batch `5.791s` (`<= 180s`), peak RSS `363,692 KiB` (`355.2 MiB <= 3 GiB`), max response `11,103,572 B` (`< 32 MB`)
- **Nop** (`bme-225-naturemedici-automated-reanalysis-nop/bme-225-naturemedici-automated-r__ckxpt8i`):
  - `verifier/reward.txt` = `0.0`, `result.json` `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `7/133` passed (`126` failed across 11/12 families), verifier wall `5.912s`

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Prefix SHA-256 & byte-length enforcement** (`tests/verify.py`): Independently recomputed SHA-256 of `pipeline.py` (`876d22c1...`) and prefixes through `# Extension point` in `run_small_filtering.py` (`2896` B, `3515745b...`) and `utils.py` (`2177` B, `39c557d1...`) — exact byte-for-byte match.
2. **Multiplexed `rack` channel order & Markov `reset` across zero-depth sites** (`tests/ref_math.py` lines 7–15, 527–554): `RACK_PERMS` matches `MFS, MSF, FMS, FSM, SMF, SFM` exactly, ignores `reset` at site `0`, and applies `(1 - reset) * alpha[a] + (reset / 6) * sum(alpha)` at every site `i > 0` including zero-depth sites.
3. **Focus 3-stage contingent DP & `1e-8` tie-breaking** (`tests/ref_math.py` lines 206–347): Normalizes submitted `law`, includes all pairs in `E` (even touching already-consumed sites) in stage charges, skips zero-probability report branches (`pr > 0.0`), and uses a fair `1e-11` floating-point boundary guard around the contract's `1e-8` tie window.
4. **Direct partner exclusions without phase-confirmation propagation** (`tests/ref_math.py` lines 42–56 & `ev_direct_partner_exclusions_no_propagation`): Excludes only direct equal `confirmed` and identical non-null `phase`, matching `CONTRACT.md` and `pipeline.py` (`find_comp_hets` + `FamilyCheck`), while `check_response_format_and_consistency` enforces phase-propagated verified origins to `1e-7`.

---

## 7. Final Decision
All hard gates pass with **0 defects** and strong empirical discrimination across every axis (including Round-1 regression). Approved as **`ready_for_luna`** with score **98 / 100**.
