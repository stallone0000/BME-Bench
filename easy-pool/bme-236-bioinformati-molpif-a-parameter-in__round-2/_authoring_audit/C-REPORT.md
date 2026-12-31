# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-236-bioinformati-molpif-a-parameter-in` (Round 2)

## Verdict Summary
- **Status**: `ready_for_luna`
- **Score**: `96 / 100`
- **Real-Systems Verified**: `true`
- **Anonymity Clean**: `true`
- **Native Harbor Receipts**: `oracle = 1.0` (`57/57`, `0` exceptions, `93.38s`), `nop = 0.0` (`0` exceptions)
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **Paper metadata (`seed_spec.json`)**: `pub_year = 2026` (Bioinformatics 42(6), btag323 / arXiv:2507.13762v4).
- **Full-text artifacts on disk**:
  - `authoring/bme-236-bioinformati-molpif-a-parameter-in/paper.pdf`: Valid `PDF document, version 1.4, 7 page(s)`.
  - `authoring/bme-236-bioinformati-molpif-a-parameter-in/paper.txt`: `45,566` bytes (`>= 14,000` chars).
- **Upstream repository (`upstream-repo/`)**: Present at exact `head_sha = dae95cd665f6c3c76290728372eddfb9f34713f5`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Provenance mapping (`PROVENANCE.md`)**: Concrete section/equation-to-file table mapping §§2.1–2.5, eqs. 1–13, §§3.1–3.2, and §4 to `core/models/bfn_base.py`, `core/models/pif4sbdd.py`, `core/models/common.py`, `core/utils/transforms.py`, and `example/AMY3_pose2_*.{pdb,sdf}`, clearly separating upstream kernels from Round 1/2 benchmark extensions.
- **Critical-path upstream source integration**:
  - `environment/core/models/common.py` (`GaussianSmearing`) is line-for-line identical to `upstream-repo/core/models/common.py:7–27`.
  - `environment/core/models/bridge.py` (`BFNBase.continuous_var_interpolation_update`, `BFNBase.discrete_var_interpolation_update`, `dirichlet_kl_batch`) directly preserves `upstream-repo/core/models/bfn_base.py:14–35,94–135`.
  - `environment/core/models/typeset.py` (`MAP_ATOM_TYPE_AROMATIC_TO_INDEX`) is line-for-line identical to `upstream-repo/core/utils/transforms.py:48–62`.
  - `environment/core/models/model.py` subclasses `BFNBase`, computes channel-10 receptor-ligand contacts via `GaussianSmearing().double()(dist)[:, 10]` on `reconstruct(case)`, and dispatches to `interdependency_modeling` and `sample`.
  - Anti-bypass verified: `tests/verify_main.py` enforces exact SHA-256 digests on `bridge.py`, `common.py`, and the 1,548-byte prefix of `model.py`, plus subclass dispatch & contact propagation (`< 1e-11`); Role B's `standalone_bypass` control failed (`0.0`, `4/57`).

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)
- Case-insensitive grep across the entire `tasks/bme-236-bioinformati-molpif-a-parameter-in/` tree for paper title, author names, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, example PDB/ligand names, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches**.
- `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and contains no `[verifier.environment]` block.
- `environment/NOTICE` preserves clean GPL-3.0 licensing notice with zero identifying provenance leaks.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic biomedical computation**: Combines continuous/discrete molecular BFN parameter-interpolation flow likelihoods (`v = 0.009^t`, 3D ligand endpoint coordinates + 13-class element/aromaticity Dirichlet simplex), NMR-like dwell-weighted `r^-6` effective distance restraints with bounded residuals (`|r| <= 2.5`), absorbing first-contact receptor-pocket kinetics (`GaussianSmearing` 3.5 Å channel, 0.70/0.30 readout corruption), piecewise-linear 16-channel instrument drift calibration with missingness and 12× entrywise/whole-standard contamination, exact combinatorial trajectory/bijection marginalization, and 8-particle physically admissible conformational ensemble compression.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, caps BLAS/OMP/Torch threads to 2 (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and executes 100% offline deterministically.
  - Peak memory in Harbor `oracle` run is `1037.9 MiB` (`<= 3072 MiB` budget, `gpus = 0`).
- **Oracle solution hygiene**: `solution/solve.sh` compiles local C++17 modules (`calibration.cpp`, `exact.cpp`, `exchange.cpp`, `refine.cpp`) and appends the two required methods after the protected `model.py` prefix. Zero references to `/tests/`, verifier internals, or external data.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **Non-shortcuttable structure**: Requires simultaneous mastery of (a) segmented robust multi-channel drift calibration under missingness and 12× entrywise/whole-standard contamination, (b) exact combinatorial Held-Karp posterior marginalization over `H * N!` (`N <= 14`) with hard restraint pruning and absorbing contact kinetics, and (c) multi-objective 8-particle admissible ensemble compression across `X`, `Y`, `B`, `R`, `F`.
- **No algorithm leakage**: `instruction.md` and `environment/CONTRACT.md` define the generative/observation laws, invariants, exact grading formulas, and 25 inclusive ceilings without prescribing solver algorithms.
- **100% fairness & headroom**:
  - All hard checks (`2e-6` conservation and calibrated exact posterior tolerances, `|r| <= 2.5` particle support, `<= 1,048,576` B `.npy` serialization, `<= 1e-12` reverse-replay determinism, `< 1e-11` contact propagation) and all 25 quantitative limits are fully derivable from `CONTRACT.md`.
  - Minimum oracle headroom across all 25 limits is **`+18.01%`** (`F_Split`: `0.0799` vs `0.0975`), comfortably meeting the `>= 15%` fairness criterion; binding axes fall in `18.0%–25.2%`.
  - Runtime safety margin: `93.38s` vs `600s` verifier timeout (`6.43×`); main worker `92.12s` vs `500s` (`5.43×`).
- **Discrimination controls verified in `b-controls/r2_blind/logs/`**:
  - `harbor_nop`: `0.0`
  - `standalone_bypass`: `0.0` (`4/57`)
  - `decoupled_static_drift`: `0.0` (`38/57`)
  - `strong_rowwise_robust`: `0.0` (`42/57`)
  - `strong_segmented_wls`: `0.0` (`34/57`)
  - `strong_em_iid_sample`: `0.0` (`42/57`)
  - `r1_winner` (Round 1 winning agent): `0.0` (`32/57`, `0/25` SLAs across all 4 regimes)

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)
- **Harbor receipts verified directly on disk** (timestamps `2026-12-31 14:33` postdate final `tasks/` edits at `14:31`):
  - `synth/b-verify-jobs/bme-236-bioinformati-molpif-a-parameter-in-oracle`: `reward.txt = 1.0`, `result.json` `exception_info: null`, `n_errored_trials: 0`, `verifier/results.json` shows `57/57` passed across all 7 families (`total_sec = 93.378`).
  - `synth/b-verify-jobs/bme-236-bioinformati-molpif-a-parameter-in-nop`: `reward.txt = 0.0`, `result.json` `exception_info: null`, `n_errored_trials: 0`, fails cleanly at `NotImplementedError`.
- **Direct ground-truth spot-checks against `CONTRACT.md`**:
  1. **Digest integrity**: Verified live SHA-256 digests of `bridge.py`, `common.py`, and the 1,548-byte `model.py` prefix ending at `    def interdependency_modeling(` match `tests/verify_main.py` byte-for-byte.
  2. **Exact Held-Karp DP (`tests/dp_exact.c`)**: Verified max-plus potential shift `phi` guarantees transition shifts `d <= 0` (no overflow), `Z_shifted >= 1.0` (no underflow), exact potential cancellation in `alpha * beta`, and exact pairwise bond marginalization `P(G[A[i], A[j]] = 1 | h)` with symmetric zero-diagonal output.
  3. **Observation law & scoring (`tests/workloads.py`)**: Verified `v = 0.009^t`, `r^-6` dwell-weighted `d_eff`, `|r| <= 2.5` support masking, absorbing first-contact `J` with `lambda == 0` guard, `0.70/0.30` readout mixture, unrenormalized Dirichlet KL matching `bridge.py:dirichlet_kl_batch`, `U = 0.15 ||mass - M||^2`, `W = 0.05 sum M(1-M)`, floor coefficients `f`, and all 25 ceilings match `CONTRACT.md` verbatim.
