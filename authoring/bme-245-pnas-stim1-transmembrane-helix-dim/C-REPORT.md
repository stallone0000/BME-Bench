# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-245-pnas-stim1-transmembrane-helix-dim`

**Verdict**: `ready_for_luna`  
**Score**: **95 / 100**  
**Defects**: **0**

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year & venue | `seed_spec.json`: `pub_year = 2025`, PNAS 2025 (`doi:10.1073/pnas.2506516122`), bioRxiv preprint `2025.03.09.638703` (posted March 13, 2025) | PASS |
| Full-text PDF & text on disk | `paper.pdf`: valid PDF v1.5, 27 pages, 9.7 MB; `paper.txt`: 82,286 bytes (`>= 14,000` chars) | PASS |
| `PROVENANCE.md` mapping | Maps paper §§2.1–2.6, 4.1–4.9, Figs. 2 & 5, Eqs. 1–3 directly to `aimmd/base/rcmodel.py`, `aimmd/base/trainset.py`, `aimmd/ops/selector.py`, `aimmd/distributed/pathmovers.py`, `aimmd/analysis/hipr.py`, and `aimmd/symreg/` | PASS |
| Official `upstream-repo/` | Present with `origin = https://github.com/bio-phys/aimmd` and verified `HEAD = c117fa88ae1ae2221c75987ff1dc81e100c1a99e` matching `seed_spec.json` and `PROVENANCE.md` | PASS |
| Substantive critical-path integration | Verbatim upstream nonblank/noncomment line overlap: `core/rcmodel.py` prefix **76/82 (92.7%)** vs `aimmd/base/rcmodel.py`, `core/trainset.py` **162/166 (97.6%)** vs `aimmd/base/trainset.py`, `core/selector.py` prefix **38/39 (97.4%)** vs `aimmd/ops/selector.py`; `core/LICENSE` byte-identical to upstream GPLv3. Enforced via byte-for-byte SHA-256 checks, 5-file isolated staging, no-override audit, and live call-path tracing (`standalone_bypass = 0.0`) | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Zero provenance leaks** across all 19 files in `tasks/bme-245-pnas-stim1-transmembrane-helix-dim/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - Zero occurrences of paper title, authors (`Horvath`, `Hummer`, `Jung`, `Grabmayr`, `Fahrner`, `Romanin`), target/repo identifiers (`STIM1`, `aimmd`, `bio-phys`), venue (`PNAS`), DOIs, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs.
  - Only standard FSF GPLv3 URLs (`https://www.gnu.org/licenses/`, `http://fsf.org/`) appear in the preserved GPLv3 headers and `core/LICENSE`.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Authentic computational biophysics & systems engineering**: Models two 37-residue transmembrane helices on a cylindrical `(approach, packing phase)` lattice with 77-channel coarse geometric CVs (matched backbone/side-chain switching contacts with glycine substitution, center distance, and unsigned tilt angles). Combines restrained short-run CTMC jump counts under spatially varying degraded capture with archive-biased released first-passage shooting pairs, requiring coupled inverse reversible kinetics, sparse-LU harmonic committor PDE differentiation, archive-bias Fisher scoring, and stock-constrained Pareto restart allocation through the upstream `RCModel` / `RCModelSelector` / `TrainSet` hooks.
- **Container & resource compliance**:
  - `environment/Dockerfile` builds from authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically (`gpus = 0` follows the documented CPU feasibility exception).
  - Measured peak child RSS: `369.74 MiB` (`rusage_maxrss = 375.84 MiB`), well below the `3072 MiB` (`3 GiB`) cap.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Non-shortcuttable & non-leaky**: `CONTRACT.md` specifies exact physical definitions, observation schemas, integration hooks, restart budget constraints, loss formulas, and 13×5 SLA ceilings without leaking algorithmic recipes (orthogonal spectral/polynomial basis design, capture-fraction mixture EM, implicit harmonic Jacobian, coupled Fisher scoring, or constrained Pareto water-filling).
- **Solution cleanliness**: Line-by-line review of `solution/solve.sh`, `solution/rcmodel.py` (195 lines), and `solution/selector.py` (21 lines) confirms pure offline statistical-physics inference and optimization with zero `/tests/` access, zero I/O, and zero hardcoded answers.
- **Fairness & headroom**:
  - On Role A's dev/validation draws, oracle headroom spans `15.81%–24.30%` across all 65 SLA checks (pooled `18.37%–20.52%`).
  - On Role B's strictly blind, unmodified independent verifier, oracle passes **87 / 87** checks with median headroom **21.02%** (`10.89%–42.8%`; 52/65 checks `>= 15%`; pooled `[+18.9%, +21.8%, +40.6%, +22.6%, +14.8%]`). The slightly tighter `reactive_coverage` cells (`10.9%–14.9%`, vs `+15.8%–24.5%` on `split_regret`) stem solely from the oracle's fixed Pareto scalar `0.104` on Role B's independent barriers, confirming fair headroom without post-hoc verifier tuning.
- **Wrong-control discrimination (verified against `b-controls/r2/summary.json` and logs)**:
  - `nop` (Harbor native): `0.0` (`32/87`, fails restart budget + 54 SLA checks)
  - `standalone_bypass`: `0.0` (`5/6`, halted at `interface_probe`)
  - `decoupled_naive`: `0.0` (`35/87`, fails 52 SLA checks across all 13 groups)
  - `strong_competent_nomix` (full coupled PDE + `U` + `L` + exact Pareto planner, omitting capture mixture): `0.0` (`48/87`, fails `comm`, `edge`, `eq` across all 13 groups)
  - `strong_competent_noL` (full mixture + coupled PDE + `U` + exact Pareto planner, omitting archive bias `L`): `0.0` (`48/87`, fails `comm`, `edge`, `eq` across all 13 groups)
  - `strong_competent_planner` (exact inference + classical capped reactive-density heuristic): `0.0` (`74/87`, fails `split_regret` across all 13 groups)
  - `archived_r1_winner` (Round-1 winning strategy): `0.0` (`81/87`, fails `neighbor_differences` across all 6 physical groups)

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)

### Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

- **Oracle** (`bme-245-pnas-stim1-transmembrane__q9NFCnx`):
  - `verifier/reward.txt = 1.0`, `result.json` has `exception_info = null`, `reward_valid = true`, `task_checksum = 61e4bc2213f4d1c21d810d328af421fe5ccb97c081c49c5c346097e87c029ab6`.
  - `verifier/results.json`: **87 / 87 pass** across all 7 families (`integrity: 5/5`, `interface_probe: 9/9`, `batch_execution: 2/2`, `hard_constraints: 6/6`, `pooled_sla: 5/5`, `acquisition_regimes: 30/30`, `physical_groups: 30/30`) in `54.139 s` (`11.1×` timeout headroom vs `600 s`), `proc_vmhwm = 369.74 MiB`.
- **NOP** (`bme-245-pnas-stim1-transmembrane__eAe885k`):
  - `verifier/reward.txt = 0.0`, `result.json` has `exception_info = null`, `reward_valid = true`, matching `task_checksum = 61e4bc2213f4d1c21d810d328af421fe5ccb97c081c49c5c346097e87c029ab6`.
  - `verifier/results.json`: **32 / 87 pass** (`55` fail).
- **Timestamp integrity**: All task files in `tasks/bme-245-pnas-stim1-transmembrane-helix-dim/` strictly predate both Harbor trial completion timestamps.

### Direct Ground-Truth Spot-Checks Against `CONTRACT.md`

1. **Exact CTMC Committor & Detailed-Balance Short-Run Rates (`tests/workload.py`)**: Verified symmetric edge conductances `Gr = Dr * exp(-0.5*(F[:-1]+F[1:]))` and `Gc = Dc * exp(-0.5*(F+roll(F,-1,1)))` in `solve_exact_process`, boundary condition `p=0` at row `0` and `p=1` at row `N-1`, and directional short-run rate array `(i-1,j), (i+1,j), (i,j-1), (i,j+1)` with `F_short = F + U` and `gamma` degraded capture in `[0.04, 0.32]` (`loss_p <= 0.20`). Exact match to `CONTRACT.md`.
2. **Restart Stock Cap & Exact Optimal `C*` (`tests/workload.py`, `tests/grade.py`)**: Verified `stock = 4 + bincount(ids - m)`, `cap = 2.5 * stock / sum(stock)`, hard check `max(s - cap) <= 1e-10`, and greedy sorting by `(p_true - 0.5)^2` for exact fractional-knapsack LP optimum `C*` with zero tolerance. Exact match to `CONTRACT.md`.
3. **5-Metric Loss Formulas, 13×5 Group Ceilings & Frozen SHA-256 Digests (`tests/grade.py`)**: Verified `|E| = (2N-3)M` edge count (including both boundary radial connections and periodic interior column edges), all 5 squared-loss definitions and RMS aggregation, all 13 group masks (`864` pooled, `6×144` acquisition, `5×288` single+combined physical, `1×144` combined-only), all 45 numeric thresholds in `GROUP_LIMITS`, and all 5 frozen full-file / prefix SHA-256 hashes against `environment/`. 100% exact match.

---

## 6. Conclusion

All mandatory authenticity, paper/repo grounding, anonymity, anti-shortcut, fairness, wrong-control discrimination, and native Harbor 0.28.0 receipt checks pass with zero defects. Approved as **`ready_for_luna`** (score **95/100**).
