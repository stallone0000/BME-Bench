# Role C Independent Engineering, Real-BME-Systems & Anonymity Audit Report

**Task ID:** `bme-236-bioinformati-molpif-a-parameter-in`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`, offline 2-CPU execution)  
**Verdict:** **`ready_for_luna`**  
**Score:** **`96 / 100`**  
**Defects:** `0`

---

## 1. Itemized Audit Checklist

| Audit Gate | Status | Evidence & Independent Verification |
|---|---|---|
| **1a. 2025–2026 Full-Text Paper Verification** | **PASS** | `seed_spec.json` records `pub_year: 2026` (Bioinformatics 42(6), btag323, June 2026; arXiv:2507.13762v4, 26 May 2026). `paper.txt` exists (`45,566` bytes `>= 14,000` chars) and `paper.pdf` exists as a valid PDF (`PDF document, version 1.4, 7 page(s)`). `PROVENANCE.md` maps §§2.1–2.5, §§3.1–3.2.7, and eqs. 1–13 to exact upstream repo paths and line ranges. |
| **1b. Official Upstream Repo & Critical-Path Grounding** | **PASS** | `upstream-repo/` exists with `git rev-parse HEAD == dae95cd665f6c3c76290728372eddfb9f34713f5` (exact match to `seed_spec.json` & `PROVENANCE.md`). Confirmed direct source extraction of `BFNBase`, `dirichlet_kl_batch`, `continuous_var_interpolation_update`, `discrete_var_interpolation_update` (`bridge.py`), `GaussianSmearing` (`common.py`), and `MAP_ATOM_TYPE_AROMATIC_TO_INDEX` (`typeset.py`) into `ScoreModel(BFNBase)` (`model.py`). Protected digests + live dispatch spy enforce critical-path usage; `ctrl2_bypass` (`standalone-bypass`) fails at `0.0` (`2/23`). |
| **1c. Day-1 Anonymity & Zero Provenance Leaks** | **PASS** | Exhaustive case-insensitive grep across all files in `tasks/bme-236-bioinformati-molpif-a-parameter-in/` returned **0 matches** for paper title, authors, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URL, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). `task.toml` has `author_name = "BME-Bench"` and no `[verifier.environment]`. |
| **2. Real-BME-Systems Authenticity** | **PASS** | Authentic computational structural biology / SBDD problem grounded in Gaussian-Dirichlet parameter interpolation flow (`v = 0.009^t`), 13-class element/aromaticity typing, covalent graph & scaffold preservation across torsional conformer poses, and receptor-pocket `GaussianSmearing` contact evaluation. `Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets 2-thread env vars, runs 100% offline deterministically, and peaks at `539.03 MiB` RSS (`<= 3 GiB`). |
| **3a. Anti-Shortcut & Non-Leakage** | **PASS** | Requires exact conditional Bayesian posterior inference over `H` poses × `N!` bijections (`N <= 14`, including `1e-180` simplex entries) coupled with non-convex 4-axis (`X, Y, B, R`) discrete 8-particle ensemble compression over 2,016 shuffled hidden RDKit-embedded drug-like ligands across 12 regimes. `CONTRACT.md` specifies the exact mathematical contract with zero algorithm recipe leakage. |
| **3b. 100% Fairness & Oracle Headroom (`>= 15%`)** | **PASS** | Every checked requirement, unit/coordinate convention, hard invariant, metric formula, and inclusive threshold in `tests/grade.py` & `tests/worker.py` is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. All 4 continuous SLAs have `>= 15%` oracle headroom both pooled (`+15.09%` X, `+26.12%` Y, `+21.77%` B, `+19.96%` R) and worst-group (`+31.45%` X, `+28.29%` Y, `+25.26%` B, `+22.37%` R). Zero flaky microbenchmarks (`31.82 s` total verifier vs `600 s` limit = `18.86×` margin). |
| **3c. Baseline Discrimination & Oracle Cleanliness** | **PASS** | Verified in `b-controls/controls_summary.json` and per-control `results.json` logs (all freshly executed after final `build_suite.py` mtime): `ctrl1_nop = 0.0`, `ctrl2_bypass = 0.0`, `ctrl3a_decoupled_x = 0.0`, `ctrl3b_exact_iid = 0.0`, `ctrl4a_strong_greedy = 0.0`, and competent `ctrl4b_strong_2opt` (exact DP + marginal Hungarian + full 4-objective C++ 2-opt) fails `0.0` (`54/63`, failing `pooled_B`, `pooled_R`, and 7 distinct hidden groups). Independent `blind_feasibility_sa` passes `1.0` (`63/63`). `solution/solve.sh` is clean, deterministic, compiles local C++ helpers, and never touches `/tests/`. |
| **4. Native Harbor 0.28.0 Receipts** | **PASS** | Verified unmodified task state vs Harbor runs (`build_suite.py` mtime `21:53:40+08:00`, Harbor `oracle` started `13:53:41Z`, `nop` started `13:54:37Z`, matching `task_checksum: 9fea63d987288fffa9e14861220fcd8488cf969f898cf5664ef2dc2ec4aed2cc`). Both runs have `exception_info: null` and `reward_valid: true`. |

---

## 2. Verified Role B Native Harbor 0.28.0 Receipts

| Job | Trial Dir | `reward.txt` | `exception_info` | Checks (`results.json`) | Verifier Wall Time |
|---|---|---:|---|---|---:|
| **Harbor `oracle`** | `bme-236-bioinformati-molpif-a-parameter-in-oracle/bme-236-bioinformati-molpif-a-pa__GvcyL8b` | **`1.0`** | `null` | `63 / 63` across 16 families (`2,016` hidden + `24` reversed-order determinism cases) | `31.82 s` (worker `22.12 s`, peak RSS `539.03 MiB`) |
| **Harbor `nop`** | `bme-236-bioinformati-molpif-a-parameter-in-nop/bme-236-bioinformati-molpif-a-pa__4mXPgVb` | **`0.0`** | `null` | `4 / 23` (`19` failed) | `4.13 s` |

---

## 3. Independent Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **Protected Source Digests (`tests/grade.py`):** Independently hashed `environment/core/models/bridge.py`, `common.py`, and the `1,548`-byte prefix of `model.py` ending at `    def interdependency_modeling(`. All three SHA-256 digests match `EXPECTED_*_SHA` in `tests/grade.py` identically.
2. **Observation Likelihood & Dirichlet-KL Formulation (`tests/grade.py` vs `bridge.py` & `CONTRACT.md`):**
   - For Dirichlet observation concentration $\alpha_c = v/13 + (1-v)\mathbf{1}_{c = k_a}$, the normalizing constant and baseline $\prod_c s_{i,c}^{v/13 - 1}$ factor out identically across all atoms $a$, leaving $(1-v)\log s_{i, k_a}$ as the exact log-likelihood contribution. Matches `grade.py:92`.
   - For `dirichlet_kl(q, r)` with $a_1 = 0.64 q + 0.36/13$ and $a_2 = 0.64 r + 0.36/13$, $\sum a_1 = \sum a_2 = 1.0$, so the $\log\Gamma(\sum \alpha)$ and $\psi(\sum \alpha)\sum(a_1 - a_2)$ terms in `bridge.py:dirichlet_kl_batch` vanish identically, leaving $\sum_c [\log\Gamma(a_{2,c}) - \log\Gamma(a_{1,c}) + (a_{1,c} - a_{2,c})\psi(a_{1,c})]$. Matches `grade.py:73-77` and `CONTRACT.md`.
3. **Contact Kernel (`core/models/common.py` & `model.py` vs `grade.py` & `CONTRACT.md`):**
   - `GaussianSmearing` fixed offset index 10 is `3.5` with `coeff = -0.5 / (1.0 - 0.0)^2 = -0.5`, so `GaussianSmearing().double()(dist)[:, 10]` equals $\exp(-0.5 (d - 3.5)^2)$ exactly. Matches `CONTRACT.md`, `worker.py:74`, and `grade.py:118`.
4. **Walecki Hamiltonian Path Coverage (`tests/exact_dp.cpp`):**
   - Independently verified in Python that the Walecki construction in `exact_dp.cpp:118-130` generates valid permutations of `0..N-1` covering every unordered pair $\binom{N}{2}$ for every $N \in [2, 14]$ (both even and odd $N$). Cross-checked by `oracle` vs `exact_dp.cpp` agreement across all 2,016 cases (`max |mass diff| = 4.11e-15`, `max |bonds diff| = 9.83e-15`).

---

## 4. Final Decision

All mandatory authenticity, paper/repo provenance, anonymity, fairness, anti-shortcut, baseline discrimination, and native Harbor 0.28.0 receipt checks pass with zero defects. Approved as **`ready_for_luna`** with score **`96`**.
