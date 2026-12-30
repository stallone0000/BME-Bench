# Role B Independent Blind Verification Report (Round 1)

- **Task ID**: `bme-225-naturemedici-automated-reanalysis`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (offline CPU, 2 cores, 4 GiB RAM)
- **Status**: `ready_for_c`
- **Blind Independence**: The complete hidden verifier (`tests/test.sh`, `tests/grader.py`, `tests/workloads.py`, `tests/exact_ref.py`) and independent exact Bayesian posterior solver (`b-controls/r1/ref_solver.py`) were designed, calibrated, and frozen strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without ever reading `solution/`.

---

## 1. Pre-Check & Authenticity Audit

- **Day-1 Anonymity & Provenance Scan**: All 9 files in `tasks/bme-225-naturemedici-automated-reanalysis/` (excluding `solution/` and `tests/`) match `PUBLIC-HANDOFF.md` SHA-256 digests and contain zero publication titles/authors/DOIs/arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. `tests/` was likewise scanned clean.
- **Dockerfile Hygiene**: Uses authorized base `bmebench-base-compbio-gpu:arm64`, `WORKDIR /workspace`, `PYTHONDONTWRITEBYTECODE=1`, and retains default root user.
- **Real-BME-Systems Authenticity**: Preserves upstream rare-disease reanalysis core functions (`run_small_filtering.annotate` and its ClinVar/gnomAD/AC/VEP/AlphaMissense filters; `utils.find_comp_hets` and `utils.FamilyCheck`) executed through `pipeline.py`. Requires three coupled domain extensions: stateful multi-wave compound-heterozygote release tracking (`releases`), exact treewidth-bounded Bayesian phasing & pedigree segregation over multi-sample switching long molecules + short fragments + reads + global sibling sharing (`estimate`), and optimal capacity-constrained follow-up assay scheduling with delayed `+12`-trial read updates (`dispatch`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous across all generative model likelihoods, event history rules, exact/consistency tolerances, priority arithmetic (`floor(1000*q + 0.5)`), lexicographic tie-breaking, and all 25 loss ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container verifier (`/tests/test.sh` -> `python3 -B /tests/grader.py`), offline, fresh isolated `python3 -B /workspace/pipeline.py` invocations per batch, exact per-process wall-time, `os.wait4` peak RSS, and stdout response byte accounting, plus `trap cleanup EXIT`.

### Eight Hidden Test Families (125 Total Mandatory Checks)

| Family | Checks | Scope & Adversarial Regimes |
|---|---:|---|
| `F1_integrity_and_anti_bypass` | 4 | Byte-identical `pipeline.py`, exact protected prefixes through `# Extension point` in `run_small_filtering.py` and `utils.py`, AST unshadowed core-symbol check, and isolated 30s runtime spy verifying `find_comp_hets` / `FamilyCheck` / `annotate` call counts, zero input mutation, zero stdout leakage, and zero cross-call state leakage. |
| `F2_releases_and_evidence_audit` | 16 | 15 adversarial 1–5 wave cases + cross-wave prefix causality check covering AF/AC/ClinVar/star boundaries, transcript biotype/`mane_id`/`&`-consequence substring traps, non-propagation of confirmation into `partners`, bit1+bit1 non-qualification, per-pair/per-endpoint qualifying history, star downgrades/re-upgrades, `green=False` gaps, and simultaneous gains. |
| `F3_exact_posterior_and_invariants_audit` | 56 | 41 `<= 6`-unconfirmed-site cases verified within `1e-5` against an independent brute-force enumerator over all `4 * 4^U` states (zero-depth priors, error-free observations, `dn=0`/`0.2`, phase-set confirmation propagation, max depth 250, 56-site blocks with `U<=6`, isolated `P`/`M`/`F`/`S` switching molecules, `affected=True/False`, library withdrawals, empty `pairs`) + 15 large-block (`N=40..56`, overlap up to 6, depth up to 250) numerical stability & consistency invariant checks (`1e-7` Fréchet/verified-origin/opposite-phase bounds, strict `[0,1]` range). |
| `F4_dispatch_and_ticket_audit` | 17 | Adversarial 1–5 wave dispatch cases verified against submitted scores: `slots=0/1/2`, `green=False`, prior order site consumption, `t-3` ticket expiration, consecutive group gap `<= 2` vs `> 2` across `green=False`, non-greedy 2-edge maximum-weight vertex-disjoint matching, exact lexicographic tie-breaking, and final-wave ordering. |
| `F5_cohort_A_baseline_trio_reanalysis` | 6 | 1,650 independent families x 4 waves (dynamic `+12` follow-up reads at `r+2`): format/events/invariants/dispatch + 5 Cohort A ceilings. |
| `F6_cohort_B_low_depth_artifact_stress` | 6 | 1,650 independent families x 4 waves (low parental depth, high `dn` up to 0.19, high junk/switch, long blocks up to 56 sites): format/events/invariants/dispatch + 5 Cohort B ceilings. |
| `F7_cohort_C_sibling_coupling_multimolecule` | 6 | 1,650 independent families x 4 waves (higher affected-sibling rate + heavy `S`/`M`/`F` multi-sample long molecules): format/events/invariants/dispatch + 5 Cohort C ceilings. |
| `F8_cohort_D_dynamic_churn_and_pooled_budgets` | 14 | 1,650 independent families x 4 waves (panel/ClinVar churn, library additions/withdrawals, high-switch `0.18–0.36` molecules): format/events/invariants/dispatch + 5 Cohort D ceilings + 5 Pooled ceilings across all 6,600 families x 4 waves + 3 resource budgets (`<= 480s` combined driver wall time, `<= 3 GiB` peak RSS, `< 32,000,000` response bytes). |

---

## 3. Wrong-Control & Round-0 Regression Discrimination Matrix

All controls were run privately from `b-controls/r1/` inside `bmebench-b-bme-225-naturemedici-automated-reanalysis:verify` (`--rm --cpus=2`, thread-capped) against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failed Families | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 6 / 105 | 8 / 8 | Fails runtime core check, all audits, and all 4 cohorts |
| `ctrl2_standalone_bypass` | Exact DP + releases + dispatch, shadowing `utils.find_comp_hets` | **0.0** | 15 / 125 | 8 / 8 | Caught by `F1_integrity_and_anti_bypass` (2/4, AST shadow + spy) and downstream checks |
| `ctrl3_decoupled_naive` | Exact releases + dispatch; independent single-site read-only posterior | **0.0** | 47 / 125 | 6 / 8 | Fails `F2` (15/16), `F3` (8/56), and **all 25/25 cohort & pooled ceilings** (Pooled Origin `0.0721`, Review `0.4934`) |
| `ctrl4_r0_winning_strategy` | **Archived Round-0 winning strategy**: exact releases, no `dispatch` (`[]`), exact treewidth-6 DP over reads + phase + short fragments + `(s_M, s_F)` ignoring `molecules` | **0.0** | 21 / 125 | 7 / 8 | Fails `F2` (8/16), `F3` (0/56), `F4` (4/17), and **23/25 ceilings** across Cohorts A, B, C, D & Pooled (Pooled Origin `0.0470 > 0.0452`, Spurious `0.0839 > 0.0685`, Missed `0.0797 > 0.0673`, Segregation `0.0628 > 0.0528`, Review `0.2129 > 0.1741`) |
| `ctrl5_strong_p_mols_only` | **Strong competent baseline #1**: exact releases + exact dispatch + exact DP over reads + phase + short fragments + `P` switching molecules + `(s_M, s_F)`, omitting `M`/`F`/`S` molecules | **0.0** | 98 / 125 | 2 / 8 | Fails `F3` exact posterior (30/56, 26 failures) AND `F5` Cohort A Origin ceiling (`0.028249 > 0.026700`) |
| `ctrl6_strong_rigid_mols` | **Strong competent baseline #2**: exact releases + exact dispatch + exact DP over all `P`/`M`/`F`/`S` molecules treating templates as rigid (`switch=0.001`) | **0.0** | 99 / 125 | 1 / 8 | Fails `F3` exact posterior (30/56, 26 failures) and degrades Cohort D Origin (`0.043311`) / Missed (`0.061552`) |
| `ctrl0_independent_exact` | Blind independent exact DP reference (`b-controls/r1/ref_solver.py`) | **1.0** | 125 / 125 | 0 / 8 | Matches Harbor `oracle` to all 6 decimal places on all 25 continuous SLAs (`118.93s` verify time) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt == 1.0`, **125/125 checks passed**, **0 Harbor exceptions**, `verifier_total_sec = 83.695s`, `combined_driver_sec = 72.346s` (`<= 480s`), `max_rss_mib = 268.62 MiB` (`<= 3072 MiB`), `max_resp_bytes = 2,044,269` (`< 32,000,000`).
- **Timeout Safety Ratio**: `verifier.timeout_sec / oracle_verify_sec = 600.0 / 83.695 = 7.17x` (`>= 4x` satisfied).
- **`nop`**: `reward.txt == 0.0`, **6/105 checks passed**, **0 Harbor exceptions**, `verifier_total_sec = 4.329s`.

### Oracle vs. Ceilings & Fair Headroom Table (All 25 Continuous SLAs)

| Cohort | Origin (Ceil / Headroom) | Spurious (Ceil / Headroom) | Missed (Ceil / Headroom) | Segregation (Ceil / Headroom) | Review (Ceil / Headroom) |
|---|---|---|---|---|---|
| **A** | `0.021410` (`0.0267`, **+19.8%**) | `0.026777` (`0.0418`, **+35.9%**) | `0.026793` (`0.0416`, **+35.6%**) | `0.026168` (`0.0392`, **+33.2%**) | `0.092457` (`0.1287`, **+28.2%**) |
| **B** | `0.043400` (`0.0669`, **+35.1%**) | `0.067852` (`0.0959`, **+29.2%**) | `0.064938` (`0.0944`, **+31.2%**) | `0.049678` (`0.0708`, **+29.8%**) | `0.171248` (`0.2342`, **+26.9%**) |
| **C** | `0.033954` (`0.0477`, **+28.8%**) | `0.051649` (`0.0702`, **+26.4%**) | `0.045010` (`0.0689`, **+34.7%**) | `0.033258` (`0.0489`, **+32.0%**) | `0.113536` (`0.1620`, **+29.9%**) |
| **D** | `0.036854` (`0.0454`, **+18.8%**) | `0.052864` (`0.0652`, **+18.9%**) | `0.053413` (`0.0646`, **+17.3%**) | `0.039249` (`0.0522`, **+24.8%**) | `0.133313` (`0.1738`, **+23.3%**) |
| **Pooled** | `0.034358` (`0.0452`, **+24.0%**) | `0.049872` (`0.0685`, **+27.2%**) | `0.047587` (`0.0673`, **+29.3%**) | `0.037139` (`0.0528`, **+29.7%**) | `0.127800` (`0.1741`, **+26.6%**) |

- **Minimum Oracle Headroom Across All 25 Continuous SLAs**: **`+17.32%`** (`D.missed`), with binding axes squarely in the `17%–24%` sweet spot (`D.missed +17.3%`, `D.origin +18.8%`, `D.spurious +18.9%`, `A.origin +19.8%`, `D.review +23.3%`, `Pooled.origin +24.0%`).
- Temporary Docker image `bmebench-b-bme-225-naturemedici-automated-reanalysis:verify` was removed after control runs and zero orphan containers remain.
