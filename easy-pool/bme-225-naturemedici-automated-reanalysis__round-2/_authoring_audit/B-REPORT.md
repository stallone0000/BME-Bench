# Role B Blind Independent Verification Report — `bme-225-naturemedici-automated-reanalysis` (Round 2)

## 1. Strict Blind Independence & Real-BME-Systems Pre-Check
- **Blind Protocol**: Designed, calibrated, and froze the complete hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/ref_math.py`, `tests/workloads.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 digests of all 9 public files against `PUBLIC-HANDOFF.md`. Zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames/hostnames/internal paths/mirror URLs in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Base Image & Root User**: `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64` with default root user (`gpus = 0`, CPU offline, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity**: Confirmed authentic computational systems biology rare-disease reanalysis pipeline extending real upstream compound-heterozygote filtering and pedigree segregation code (`run_small_filtering.py`, `utils.py`, `pipeline.py`) with exact joint probabilistic graphical model inference (de novo mutations, phase sets, sibling segregation, multiplexed sample-label HMM `rack`, long-range P/M/F/S template-switching molecules, multi-wave evidence updates, and 3-stage contingent active linked-phase assay planning).
- **Contract Consistency**: Every formula, tie-breaker, numerical tolerance (`1e-7` consistency, `1e-5` exact small-block posterior, `1e-8` focus dispatch tie window), resource limit, and 30-ceiling scoring matrix in `CONTRACT.md` is unambiguous and internally consistent.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-225-naturemedici-automated-reanalysis/tests/`)
Harbor 0.28.0 main-container architecture (no `tests/Dockerfile`; copies `tests/` to `/tests/` and executes `/tests/test.sh` with `trap cleanup EXIT`, capped 2-thread BLAS/OMP/Torch env, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output).

Total mandatory hidden checks: **133** across **12 structured families** (7 distinct adversarial clinical/physical regimes + 4 cohort suites + pooled + resource budgets):

| # | Hidden Family | Cases | What It Adversarially Verifies |
|---|---|---:|---|
| 1 | `core_integrity` | 4 | Byte-identical `pipeline.py`, exact SHA-256 prefixes up to `# Extension point` in `run_small_filtering.py` and `utils.py`, unshadowed upstream core APIs, isolated 30s subprocess instrumentation (`find_comp_hets` once/case, `annotate` once/snapshot, `FamilyCheck` called on indexed pairs), input non-mutation, zero stdout pollution, cross-call statelessness across identical gene/phase IDs, and zero future lookahead across prefixes. |
| 2 | `evidence_updates` | 19 | Multi-round (1–5 snapshots) edge cases: approval gaps not resetting history, Benign 0-star vs 1-star, Pathogenic 0-star AF/AC bypass without bit 4, `af=None`, `AC=4/5` & `AF=0.0299/0.03`, `am_pathogenicity=0.8499/0.85`, `protein_coding`/`snRNA`/`mane_id` NM transcript filtering, `&`-delimited consequences, `(bit1, bit1)` non-qualification, non-qualifying snapshots not polluting history, bit drop & reinstatement, star increase/decrease, text-only change, simultaneous endpoint gains, direct partner exclusions without phase-confirmation propagation, empty-events routine/focus cases. |
| 3 | `exact_posterior_audit` | 24 | Independent brute-force enumerative exact Bayesian posterior check (`<= 6` unconfirmed sites, `<= 14` total sites, tolerance `1e-5` on every `origin`, `p`, `q`, `law` entry; cross-validated to `5.94e-14` against an independent sweep-line HMM solver). Covers zero-depth priors, phase-confirmation propagation preserving site `dn`, deterministic `flip=0/switch=0/junk=0`, `rack` with `reset=0.0/1.0/mixed` and zero-depth rack gaps, depth `250` numerical stability, `P/M/F/S` molecules with template switching, `affected=True/False`, `focus` (`K=2..6`), and empty-events focus. |
| 4 | `dispatch_routine_policy` | 14 | Routine 0–2 slot policy: classic 2-slot max-weight vertex-disjoint matching trap where greedy fails, binary64 priority & tie-breaking, open ticket boundary (`t-2` vs `t-3`), consecutive-group gap (`<=2` vs `>=3`), approval gap counting toward time, prior consumed sites blocking reuse, unapproved & 0-slot empty returns. |
| 5 | `dispatch_focus_3stage` | 14 | Focus 3-stage contingent linked-phase assay planning: verified trap cases separating optimal 3-stage contingent DP from 1-stage myopic (`gap 0.067–0.316`), 2-stage (`gap 0.071–0.073`), and already-consumed-omitted charge planners (`gap 0.648–0.965`), zero-probability report branches (`flip=0`), exact ties, non-focus exclusion from `E`, final-wave (`t=4`) 3-stage projection, `slots=0`, unapproved, all-consumed. |
| 6 | `large_block_invariants_and_stress` | 16 | Large blocks up to `N=56` sites, max overlap `6` across `phase` + `fragments` + `P/M/F/S molecules` + `rack` + `focus` (`K=6`), depth `250`, extreme `bias=0.08/0.92`, `error=5e-4`, `dn=0.0/0.2`, all-zero-depth, 5-wave prefixes. Verifies strict `[0, 1]` bounds, `1e-7` consistency invariants, exact events, and optimal dispatch. |
| 7–11 | `scored_cohort_{A,B,C,D}` + `scored_pooled` | 38 | Four independent cohorts of **1,650 families × 4 interactive waves** (26,400 family-waves) executed closed-loop via `python3 -B pipeline.py`. Wave-`r` orders drive `r+1` linked phase assay molecules and `r+2` 12-trial follow-up reads; every family-wave checked for format, events, `1e-7` consistency, and exact 3-stage focus dispatch, plus all **30 loss ceilings**. |
| 12 | `resource_budgets` | 4 | Enforces cumulative driver wall time `<= 480s`, per-batch deadline `<= 180s`, exact per-child peak RSS `<= 3 GiB` (via `os.wait4` `ru_maxrss`), and response bytes `< 32,000,000`. |

## 3. Independent Wrong-Control Discrimination Matrix
All 6 independent controls (private scripts in `authoring/bme-225-naturemedici-automated-reanalysis/b-controls/r2/`) were evaluated in isolated Docker containers (`--rm --cpus=2`, 2-thread BLAS/OMP/Torch caps) against the frozen `tests/` verifier:

| Control | Description | Reward | Passed / 133 | Failed Families | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `nop` | Untouched starter workspace | **0.0** | 7 / 133 | 11 / 12 | Fails `core_integrity` (NotImplementedError), all audit & cohort families |
| `standalone_bypass` | Replaces `pipeline.py`, ignores upstream `find_comp_hets` / `annotate` / `FamilyCheck` | **0.0** | 12 / 133 | 11 / 12 | Fails `core_integrity` (SHA-256 + instrumentation) and all audit & cohort families |
| `decoupled_static` | Exact `releases` & `dispatch`; independent per-site reads + local rack QC, ignoring phase/fragments/molecules/rack HMM | **0.0** | 56 / 133 | 10 / 12 | Fails `exact_posterior_audit` (0/24), `large_block_invariants_and_stress` (0/16), all 4 cohorts + pooled (30/30 ceilings) |
| `strong_competent_no_rack_hmm` | Bug-free exact `releases`, exact 2-slot & 3-stage `dispatch`, exact sweep-line HMM over reads + phase + fragments + P/M/F/S molecules + de novo + sibling sharing; omits rack Markov `reset` coupling (`reset=1.0`) | **0.0** | 78 / 133 | 7 / 12 | Passes `core_integrity`, `evidence_updates`, both dispatch audits, and all 26,400 format/dispatch checks, yet **fails ALL 30/30 loss ceilings** (Pooled Origin `0.06233` vs `0.03541`, Spurious `0.08853` vs `0.04800`, Joint `0.35089` vs `0.23327`) + 9/24 `exact_posterior_audit` + 16/16 `large_block` |
| `strong_competent_myopic_1stage` | 100% exact Bayesian sweep-line HMM inference (including rack HMM & P/M/F/S molecules) + exact `releases` + exact routine dispatch; uses strong 1-stage myopic focus planner instead of 3-stage contingent DP | **0.0** | 107 / 133 | 7 / 12 | Fails `dispatch_focus_3stage` (9/14), `exact_posterior_audit` (23/24), `large_block_invariants_and_stress` (0/16), and dispatch optimality across all 4 scored cohorts A–D (plus degrades all 30 continuous losses vs oracle) |
| `r1_winner` (Round-1 archive) | Archived Round-1 winning strategy (`a-controls/r1_winner`) | **0.0** | 52 / 133 | 10 / 12 | Fails `core_integrity` (3/4), `exact_posterior_audit` (3/24), `dispatch_focus_3stage` (0/14), `large_block` (6/16), and all 4 scored cohorts + pooled |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table
Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `133 / 133` checks passed, `0` Harbor exceptions.
  - Verifier wall time: **106.82s** (`verifier.timeout_sec = 600.0s` = **5.62×** oracle verify time, exceeding `>= 4×`).
  - Cumulative driver time: **66.01s** (`<= 480s`), max batch: **5.79s** (`<= 180s`), peak RSS: **355.2 MiB** (`<= 3072 MiB`), max response: **11.10 MB** (`< 32.0 MB`).
- **`nop`**: `reward = 0.0`, `7 / 133` checks passed, `0` Harbor exceptions, runtime **21s**.

### Oracle vs. Strong Baseline (`strong_competent_no_rack_hmm`) vs. `CONTRACT.md` Ceilings (All 30 SLAs)

| Cohort | Metric | Oracle | Strong Baseline (No Rack HMM) | Ceiling | `(Ceil−Oracle)/Ceil` | `(Ceil−Oracle)/Oracle` |
|---|---|---:|---:|---:|---:|---:|
| A | Origin | 0.01701 | 0.04508 (FAIL) | 0.021784 | +21.9% | +28.1% |
| A | Spurious | 0.02329 | 0.06747 (FAIL) | 0.029638 | +21.4% | +27.3% |
| A | Missed | 0.02094 | 0.06138 (FAIL) | 0.030215 | +30.7% | +44.3% |
| A | Segregation | 0.01560 | 0.03946 (FAIL) | 0.023264 | +33.0% | +49.1% |
| A | Review | 0.04991 | 0.13477 (FAIL) | 0.077548 | +35.6% | +55.4% |
| A | Joint | 0.10934 | 0.28195 (FAIL) | 0.150105 | +27.2% | +37.3% |
| B | Origin | 0.04083 | 0.07827 (FAIL) | 0.050568 | +19.3% | +23.9% |
| B | Spurious | 0.05420 | 0.10502 (FAIL) | 0.070181 | +22.8% | +29.5% |
| B | Missed | 0.05088 | 0.09871 (FAIL) | 0.068072 | +25.3% | +33.8% |
| B | Segregation | 0.03617 | 0.06686 (FAIL) | 0.046423 | +22.1% | +28.3% |
| B | Review | 0.11861 | 0.23426 (FAIL) | 0.157049 | +24.5% | +32.4% |
| B | Joint | 0.22205 | 0.40892 (FAIL) | 0.340132 | +34.7% | +53.2% |
| C | Origin | 0.02597 | 0.05816 (FAIL) | 0.032119 | +19.1% | +23.7% |
| C | Spurious | 0.03669 | 0.08160 (FAIL) | 0.043552 | +15.8% | +18.7% |
| C | Missed | 0.03413 | 0.07696 (FAIL) | 0.043012 | +20.7% | +26.0% |
| C | Segregation | 0.02476 | 0.05268 (FAIL) | 0.029787 | +16.9% | +20.3% |
| C | Review | 0.08402 | 0.18556 (FAIL) | 0.097887 | +14.2% | +16.5% |
| C | Joint | 0.15894 | 0.33933 (FAIL) | 0.206866 | +23.2% | +30.2% |
| D | Origin | 0.02559 | 0.06346 (FAIL) | 0.035353 | +27.6% | +38.2% |
| D | Spurious | 0.03901 | 0.09118 (FAIL) | 0.048664 | +19.8% | +24.7% |
| D | Missed | 0.03722 | 0.08800 (FAIL) | 0.048144 | +22.7% | +29.3% |
| D | Segregation | 0.02794 | 0.05846 (FAIL) | 0.034410 | +18.8% | +23.2% |
| D | Review | 0.09346 | 0.20684 (FAIL) | 0.114389 | +18.3% | +22.4% |
| D | Joint | 0.16785 | 0.37338 (FAIL) | 0.235976 | +28.9% | +40.6% |
| **Pooled** | **Origin** | **0.02803** | **0.06233 (FAIL)** | **0.035414** | **+20.8%** | **+26.3%** |
| **Pooled** | **Spurious** | **0.04001** | **0.08853 (FAIL)** | **0.047999** | **+16.6%** | **+20.0%** |
| **Pooled** | **Missed** | **0.03741** | **0.08348 (FAIL)** | **0.047308** | **+20.9%** | **+26.5%** |
| **Pooled** | **Segregation** | **0.02729** | **0.05602 (FAIL)** | **0.033457** | **+18.4%** | **+22.6%** |
| **Pooled** | **Review** | **0.09052** | **0.19647 (FAIL)** | **0.111667** | **+18.9%** | **+23.4%** |
| **Pooled** | **Joint** | **0.16454** | **0.35089 (FAIL)** | **0.233270** | **+29.5%** | **+41.8%** |

## 5. Verdict
**`ready_for_c`**: All independent verification, discrimination, Round-1 regression, anonymity, Docker hygiene (`bmebench-b-bme-225-naturemedici-automated-reanalysis:verify` removed, 0 orphaned containers), and native Harbor 0.28.0 double-baseline checks passed cleanly.
