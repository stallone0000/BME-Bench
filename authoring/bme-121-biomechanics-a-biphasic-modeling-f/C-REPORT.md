# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-121-biomechanics-a-biphasic-modeling-f` (Round 1)

**Verdict:** `ready_for_luna`  
**Audit Score:** **96 / 100**  
**Real Defects Found:** **0**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| Publication Year | **PASS** (`2026`) | `seed_spec.json`: `pub_year: 2026`, *Biomechanics and Modeling in Mechanobiology* 25, art. 62, DOI `10.1007/s10237-026-02082-6`. |
| Full-Text Paper (`paper.txt`, `paper.pdf`) | **PASS** | `paper.txt` exists (`57,385` bytes, `>= 14,000` chars); `paper.pdf` exists and is a valid PDF (`PDF document, version 1.4, 23 page(s)`). |
| Provenance Mapping (`PROVENANCE.md`) | **PASS** | Maps paper §§2.1–2.4.3, §§3.1–3.2, and Appendices A–B directly to upstream `src/` files (`Artery.hpp`, `ArteryProfileCache.hpp`, `GlobalResidualAssembler.hpp`, `ConstitutiveModelBase.hpp`, `IsochoricModels.hpp`, `VolumetricModels.hpp`, `DecomposedModel.hpp`, `PermeabilityBase.hpp`, `PermeabilityModels.hpp`, `Gauss.hpp`, `shapeFunction.hpp`), and transparently documents synthetic Round 0/Round 1 extensions. |
| Official Upstream Repo & Exact SHA | **PASS** | `upstream-repo/` exists with verified `HEAD = c5856f98806a100fda3f9341c27cb55d18b21f74`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Critical-Path Source Integration | **PASS** | All core C++17 Eigen FEM kernels from `upstream-repo/src/` are preserved under `environment/src/` (only AD-branch removal and trailing-whitespace cleanup, preserving exact physics and double pre-stretch interpolation), locked by 23-file SHA-256 manifest `tests/public_manifest.json` (0 mismatches), compiled into `libwall.so`, and audited directly by `tests/auditor.cpp`. Role B proved `ctrl2a_standalone_newton_bypass = 0.0` (6/61) and `ctrl2b_tamper_bridge_bypass = 0.0` (4/54). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-Visible Files (`instruction.md`, `environment/**`, `task.toml`)**: Exhaustive case-insensitive regex scans found **0 leaks** of paper title, authors (`Fujiwara`, `Sugita`, `Wada`, `Otani`), institution (`Osaka`), venue (`Mechanobiology`), DOI (`10.1007/s10237-026-02082-6`), arXiv/bioRxiv IDs, or GitHub/GitLab URLs. No task-root `README.md` exists.
- **Task Bundle Hygiene (`tasks/bme-121-biomechanics-a-biphasic-modeling-f/**`)**: **0 occurrences** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) across all text files and decompressed `tests/hidden_suite.json.gz`.
- **Metadata Hygiene**: `tests/hidden_suite.json.gz` was compressed cleanly without embedded filename/timestamp metadata (`gzip compressed data, from Unix`). `solution/LICENSE` resides only in private `solution/` (never agent-visible) to satisfy upstream MIT notice requirements.
- **`task.toml` Compliance**: Verified `author_name = "BME-Bench"`, `allow_internet = false`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Resource Compliance (PASS)

- **Authentic Biomedical Engineering Computation**: Genuine axisymmetric finite-strain biphasic poroelastic arterial wall FEM (Fung exponential anisotropic deviatoric + hybrid revised volumetric solid skeleton, strain-dependent Darcy permeability, moving-boundary weak balance) coupled with a two-region saturable irreversible tracer binding perfusion assay and `2n -> n` mesh-transfer parameter identification.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, retains default `root` user (Harbor compatible), pins single-threaded BLAS/OpenMP, and runs 100% offline deterministically.
  - Verifier runs unprivileged (`nobody`) with read-only source locks, `RLIMIT_AS=2600 MiB`, `RLIMIT_FSIZE=64 MiB`, `RLIMIT_CORE=0`, and 25 ms aggregate RSS monitoring (`439.43 MiB` peak RSS for oracle vs `< 3072 MiB` limit).
- **Solution Cleanliness**: Inspected `solution/solve.sh`, `solution/NewtonSolver.cpp`, and `solution/fit.py` — zero `/tests/` references, zero hardcoded specimen data, clean coupled Newton-Raphson solver + multi-stage calibration/assay deconvolution + whitened nonlinear mesh-transfer optimizer.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Non-Triviality & Anti-Shortcut**: Not self-fuzzable or trivially convex; requires a convergent coupled C++ nonlinear FEM solver across extreme conditioned saturations and load reversals, robust deconvolution of shared drifting sinusoidal clock interference + optical drift + 4 coherent clustered registration outliers + missing cells + assay lag/detector filter/offsets/corrupted pairs, and joint nonlinear `2n -> n` mesh transfer across 6 coupled physical axes. `CONTRACT.md` specifies exact equations and acceptance criteria without leaking solver recipes.
- **Fairness & Oracle Headroom**:
  - Every tested formula, domain bound, conservation tolerance, `rho` normalization weight `w = (0.66, 0.54, 0.62, 1.04, 0.93)`, and all 30 inclusive upper bounds match `environment/CONTRACT.md` verbatim.
  - Oracle achieves **18.8%–24.7% headroom** across all 12 continuous pooled/regime metrics (`>= 15%` required):
    - Pooled means vs limits: Geometry `0.616/0.810` (24.0%), Flux `0.532/0.670` (20.6%), Uptake `0.583/0.775` (24.7%), Pressure `1.026/1.285` (20.2%), Radial `0.991/1.220` (18.8%), Hoop `0.903/1.140` (20.7%).
    - Worst regime maxes vs limits: Geometry `0.669/0.835` (19.8%), Flux `0.544/0.685` (20.6%), Uptake `0.616/0.795` (22.6%), Pressure `1.049/1.320` (20.6%), Radial `1.001/1.255` (20.2%), Hoop `0.936/1.175` (20.4%).
  - Runtime budget margin: `19.07 s` oracle verify time vs `565 s` allowance (`29.6x` headroom), zero flaky microbenchmarks.
- **Baseline Discrimination (Verified in `b-controls/round1/controls_summary.json`)**:
  - `nop`: `0.0` (`6/61`).
  - `ctrl2a_standalone_newton_bypass`: `0.0` (`6/61`, fails all 7 families).
  - `ctrl2b_tamper_bridge_bypass`: `0.0` (`4/54`, caught by SHA-256 integrity gate).
  - `ctrl3_decoupled_static_naive`: `0.0` (`31/61`, fails all 4 kinetic regimes + pooled).
  - `ctrl4_r0_exact_mech_only_8vec` (**Round 0 winning strategy upper bound**): `0.0` (`31/61`, fails all 4 kinetic regimes + pooled).
  - `ctrl5a_strong_exact_latent_no_transfer` (**omniscient 11-param ground truth without mesh transfer**): `0.0` (`41/61`, fails all 4 kinetic regimes + pooled).
  - `ctrl5b_strong_classical_11param_heuristics` (**full 11-param Cauchy/Huber IRLS with optical drift + constant-period clock + assay filter/lag/offsets**): `0.0` (`31/61`, fails all 4 kinetic regimes + pooled).

---

## 5. Role B Native Harbor 0.28.0 Receipts Verification (PASS)

Verified receipts directly on disk (identical `task_checksum = d342377e43c260cd9ab903d2916234c1c298feca141828ec571232c418ae0a96`, executed after final task file timestamps `07:39:23`):

- **Oracle (`bme-121-biomechanics-a-biphasic-modeling-f-oracle/bme-121-biomechanics-a-biphasic__mkidZ3d`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `rewards.reward: 1.0`
  - `verifier/results.json`: `61 / 61` passed across all 7 families, `elapsed_sec: 19.069`, `peak_rss_mib: 439.43` (`1,033` samples).
- **Nop (`bme-121-biomechanics-a-biphasic-modeling-f-nop/bme-121-biomechanics-a-biphasic__wnRCBU4`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `rewards.reward: 0.0`
  - `verifier/results.json`: `6 / 61` passed across 7 families.

---

## 6. Independent Ground-Truth Spot-Checks vs `CONTRACT.md` (3/3 PASS)

1. **`tests/auditor.cpp` Stress, Pressure & Solid-Area Quadrature**: Verified line-by-line against `environment/src/SolidSkeleton/ConstitutiveModelBase.hpp` (`residual_impl`) and `CONTRACT.md`. `auditor.cpp` uses the identical two-point Gauss rule, `detJ = h * 0.5`, double pre-stretch interpolation (`make_element_data` + `N(0)*...+N(1)*...`), `solid.compute_stress<double>(...)`, outward-to-inward summed pore pressure drops `-q * inv_kr`, and solid cross-sectional area quadrature `2*pi*r*(1-phi)*detJ*wts[gp]` vs `pi*(b0^2-a0^2)*(1-phi0)`.
2. **`tests/run_verifier.py` Binding Solver & Conservation Law**: Algebraically verified `solve_binding_region` against `ΔB = (H − B) k D c / (1 + k D c)` and `M + F g = (V + F) c + ΔB`, yielding exact quadratic `(V+F)(kD) c^2 + ((V+F) + kD(H-B-(M+Fg))) c - (M+Fg) = 0` solved via numerically stable Citardauq root selection, with prefix tracer conservation `|cum_in - cum_col - (MI + MO + BI + BO)| <= 1e-10`.
3. **Adversarial Solver Stress & Hidden Suite Invariants**: Verified all 6 `single_tests` (including extreme conditioned saturations `fI=1/fO=0`, `fI=0/fO=1`, `fI=fO=1` where `s` unclipped drops to `-0.02`, and `P in [0.8, 22.0]`) and reversal path-independence (`<= 1e-8`) strictly honor `CONTRACT.md`. Programmatically verified all 16 hidden specimens in `tests/hidden_suite.json.gz` satisfy every contract constraint (4 per kinetic regime, `n in {16,18,20,22,24}`, `a0 in [0.265, 0.380]`, thickness `[0.095, 0.150]`, missing cells strictly in channels 2–4 with `<= 1/row` and `<= 5/specimen`, `protocol[0][0] == 2.0`, positive `rho in [0.6795, 1.3270]`, exact target vector lengths).
