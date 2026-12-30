# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-236-bioinformati-molpif-a-parameter-in` (Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Provenance Check
- **Seed Metadata (`seed_spec.json`)**: `pub_year = 2026` (`Bioinformatics`), `title = "MolPIF: A Parameter Interpolation Flow Model for Molecule Generation"`, `paper_url = https://arxiv.org/pdf/2507.13762v4.pdf`, `repo_url = https://github.com/bleach366/molpif`, `head_sha = dae95cd665f6c3c76290728372eddfb9f34713f5`.
- **Full-Text Paper Artifacts on Disk**:
  - `paper.txt` (symlink to prefetched full text): **45,566 bytes** (`>= 14,000` chars).
  - `paper.pdf` (symlink to prefetched PDF): valid **PDF document, version 1.4, 7 page(s)**.
- **Official Upstream Repository**:
  - `upstream-repo/` exists on disk; verified `git rev-parse HEAD == dae95cd665f6c3c76290728372eddfb9f34713f5` (exact match to `seed_spec.json` and `PROVENANCE.md`).
  - Verified referenced upstream source files (`core/models/bfn_base.py`, `core/models/common.py`, `core/utils/transforms.py`) exist and directly correspond to extracted runtime code in `environment/core/models/{bridge.py,common.py,typeset.py,model.py}`.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping of paper sections/equations (§2.1–§2.5, eqs. 1–13, §3.1–§3.2.7, §4) to exact upstream repository files and line ranges, with explicit documentation of Round 1 modeling extensions.
- **Substantive Critical-Path Integration**:
  - `ScoreModel` inherits from upstream `BFNBase` (`bridge.py`), retaining `dirichlet_kl_batch`, `continuous_var_interpolation_update`, `discrete_var_interpolation_update`, `GaussianSmearing` (`common.py`, channel 10 at 3.5 Å), and the 13-class aromaticity-resolved `MAP_ATOM_TYPE_AROMATIC_TO_INDEX` (`typeset.py`).
  - `tests/grade.py` and `tests/worker.py` enforce exact SHA-256 digests on `bridge.py` (`e42783b1...`), `common.py` (`f8ef903e...`), and the 1,548-byte prefix of `model.py` (`4b751b1f...`), plus an isolated `SpyScoreModel` subclass dispatch & `contacts` propagation probe (`< 1e-11` discrepancy). Role B confirmed `ctrl2_standalone_bypass` receives reward `0.0` (fails `F1`–`F7`).

## 2. Day-1 Anonymity & Zero Provenance Leak Check
- **Automated Recursive Scan** across `tasks/bme-236-bioinformati-molpif-a-parameter-in/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - Zero occurrences of paper title, author names, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, upstream example names (`AMY3`, `CrossDocked`, `PoseBusters`, `Vina`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Check**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, no `[verifier.environment]` block, `verifier.timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

## 3. Real-BME-Systems Authenticity & Container Compliance Gate
- **Domain Authenticity**: Genuine computational structural biology inference & molecular ensemble compression task grounded in MolPIF's parameter interpolation flow:
  - Masked ligand endpoint coordinates and 13-class aromaticity-resolved Dirichlet atom-type flow (`v = 0.009^t`).
  - 4-epoch rigid-bond ligand torsional trajectories with `r^(-6)` time-averaged truncated-Gaussian distance restraints (`|z| <= 2.5`).
  - Competing-risks absorbing receptor-pocket first-contact hazards (`GaussianSmearing` at 3.5 Å center) with noisy first-contact epoch readout (`0.70` true + `0.30` uniform over 5 codes).
  - Exact joint occupancy (`mass[h,i,a]`) and covalent bond probability (`bonds[i,j]`) inference plus constrained 8-particle equal-weight trajectory compression preserving stereochemistry, covalent connectivity, hard distance support bounds, and 5 simultaneous distribution summaries (`X, Y, B, R, F`).
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, preserves default root user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and runs 100% offline deterministically on CPU (`gpus = 0`).
  - Peak RSS: `1149.6 MiB` (`<= 3072 MiB` limit); main worker wall time: `19.17 s` (`<= 500 s`); replay worker: `0.88 s` (`<= 60 s`); total verifier time: `31.74 s` (`18.9x` headroom against `600 s` timeout); max `.npy` serialization: `10,400` bytes (`<= 1 MiB`).

## 4. Anti-Shortcut, Fairness & Discrimination Gate
- **Non-Triviality**: Requires exact combinatorial forward-backward bitmask DP (`N <= 14`) with pairwise truncated-Gaussian support constraints and covalent-graph bond marginals, coupled with constrained 8-particle discrete multi-objective distribution optimization across Euclidean (`X, B, R, F`) and asymmetric Dirichlet-KL (`Y`) objectives. Neither self-fuzzable nor a self-certifiable convex KKT shortcut.
- **No Recipe Leakage**: `CONTRACT.md` defines the exact generative law, interface, invariants, metric formulas, and ceilings cleanly with zero algorithmic recipes.
- **Solution Integrity**: Audited `solution/solve.sh`, `head.inc`, `exact.py`, `reduce.py`, and C++ helpers — zero references to `/tests/`, `/logs/verifier`, or hidden verifier code.
- **Oracle Headroom**: Verified across all 25 continuous SLAs (5 pooled + 20 regime ceilings). Minimum headroom is **`+18.66%`** (pooled `X`: `0.008175 <= 0.01005`), with `+23.53%` on pooled `F` (`0.014834 <= 0.01940`) and `+18.79%` to `+68.96%` across all 4 regimes — cleanly meeting `>= 15%` everywhere.
- **Control Matrix Verification** (`b-controls/r1_controls/r1_controls_summary.json`):
  - `ctrl1_nop`: `0.0` (4/11 pass, fails `F2`–`F8`).
  - `ctrl2_standalone_bypass`: `0.0` (8/59 pass, fails `F1`–`F7`).
  - `ctrl3_decoupled_naive`: `0.0` (10/59 pass, fails `F2`–`F7`).
  - `ctrl4_round0_winner_no_F` (upgraded Round-0 winning strategy ignoring `F`): `0.0` (54/59 pass, fails all 4 regimes + pooled on `F = 0.13124` vs `0.01940`).
  - `ctrl5_strong_prob_round` (exact DP + top-K probability rounding): `0.0` (34/59 pass, fails all 25 SLAs across `F3`–`F7`).
  - `ctrl6_strong_greedy_herding` (exact DP + unweighted greedy herding over all 5 metrics): `0.0` (53/59 pass, fails `F3`–`F7` on `X` and `R`).
  - `ctrl7_strong_no_B_l2Y` (exact DP + 1-opt on `X,R,F` + L2 on `Y`): `0.0` (54/59 pass, fails `F3`–`F7` on `F`).

## 5. Verified Native Harbor 0.28.0 Receipts (Role B)
Inspected actual Harbor artifacts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-236-bioinformati-molpif-a-parameter-in-{oracle,nop}`:
- **Checksum & Freshness**: Both trials ran after all edits to `tasks/bme-236-bioinformati-molpif-a-parameter-in/` and match identical `task_checksum = 61ad7ebfe774210f3ef07d208910a626d32a15879af80ff9348d733c7ade05c4`.
- **Oracle Trial (`bme-236-bioinformati-molpif-a-pa__XPK8Buw`)**:
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info == null`, `reward_valid == true`.
  - `verifier/results.json`: **59 / 59 pass** across all 8 families (`F1`–`F8`), `boundary_max_mass_err = 1.67e-14`, `main_max_mass_err = 2.13e-14`, `replay_max_mass_diff = 0.0`, `replay_max_bond_diff = 0.0`, `total_verifier_sec = 31.74 s`.
- **Nop Trial (`bme-236-bioinformati-molpif-a-pa__R2AZjH7`)**:
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info == null`, `reward_valid == true`.
  - `verifier/results.json`: **4 / 11 pass** (7 failed cleanly on `NotImplementedError`).

## 6. Direct Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)
1. **Unary Log-Potentials (`tests/grade.py:69-77`)**: Verified `v = 0.009**t`, isotropic Gaussian `obs` log-likelihood, Dirichlet `simplex` kernel `(1-v) * log(simplex[i, kinds[a]])` (exact since Dirichlet normalizer is permutation-invariant over one-hot channels), and first-contact `readout` axis transpose `q_lat_free[:, :, readout]` `(H, a, i) -> (H, i, a)` with `0.70 * q + 0.06`.
2. **Pairwise Truncated-Gaussian Restraints & Support Guard (`tests/grade.py:79-92,184-187`, `tests/suite_gen.py:113-119`)**: Verified `r^(-6)` dwell-weighted effective distance, inclusive `|z| <= 2.5` support enforcement for every link of every particle, and `suite_gen.py`'s `1e-5` exclusion buffer around `|z| = 2.5` preventing floating-point boundary flakiness.
3. **Dirichlet KL (`Y`) & Type-Resolved First-Contact Tensor (`F`) (`tests/grade.py:121-130,200-230`)**: Verified `dirichlet_kl_rows` matches `0.64 q + 0.36/13` and `bridge.py`'s `dirichlet_kl_batch` in natural logarithms, `E[K(Y[i], mu_Y[i])]` sums over `mu_Y[:, k] * K(e_k, mu_Y)`, and `var_F` uses exact `Y[i,k]^2 = Y[i,k]` identity with `max(1e-8, ...)` variance floor.
4. **Exact Covalent Bond Marginals (`tests/exact_dp.cpp:208-334`)**: Verified greedy vertex-cover edge ownership plus forward-backward Markov-chain propagation covers every ordered pair `(i, j)` (`i != j`) exactly once; independently cross-validated to `2.13e-14` against Role A's `solution/exact.cpp` across all 3,092 hidden cases.

---

**Decision**: Approved (`ready_for_luna`, score `96`).
