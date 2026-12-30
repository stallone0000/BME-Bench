# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-167-physicsinmed-magnet-free-proton-th` (Round 2)

- **Auditor**: Role C (Independent Quality, Real-BME-Systems Authenticity & Anonymity Auditor)
- **Task ID**: `bme-167-physicsinmed-magnet-free-proton-th` (`T10_TDST`, stack: `physics-robotics`, `linux/arm64`)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Verification — PASS

- **Publication Year & Full Text**: Verified in `seed_spec.json` and `paper.txt` (`pub_year = 2026`, arXiv:2606.03562v1, 2 Jun 2026, *Physics in Medicine & Biology*, DOI `10.1088/1361-6560/aeb103`).
- **Disk Artifacts**:
  - `authoring/.../paper.txt` exists (`61,675` bytes, well above the `14,000`-char minimum) and contains full paper text + supplements.
  - `authoring/.../paper.pdf` exists (`6,079,176` bytes, valid `PDF document, version 1.7`).
  - `authoring/.../upstream-repo/` exists with exact verified `git rev-parse HEAD = ca72f149276d672547b01f92ac36cd3adaf6fa0a`.
- **Provenance Grounding (`PROVENANCE.md`)**: Concrete mapping verified between paper sections/equations/tables (`§2.1 Fig 1, Tables 1–2, Supp B.1`; `§§2.2–2.3 Figs 2–3, Table 3, §3.1, Supp A`; `§2.4 Eq 1, Fig 4, Supp B.2`; `§2.4 Eqs 2–6, Tables 4–5, Supp B.3`; `Eqs 7–8, §§3.2, 4.2, Supp C.2`) and existing files in `upstream-repo/` (`Simulations/phantom.py`, `Simulations/lookup_tables.py`, `Simulations/SimuPT.py`, `Simulations/pre_generate_beams.py`, `TimeCalculation/SVB.py`, `TimeCalculation/PreProcess_TimeCalc.py`, `WeightOptimisation/Optimisation.py`, `WeightOptimisation/utils.py`, `Configs/doseTopas_170MeV.mha`, `Configs/config.yaml`, `main.py`).
- **Critical-Path Upstream Code Integration**: `TimeCalculation/SVB.py` (`Point`, `OrderPoints_SVB`), `Simulations/SimuPT.py` (`Environment.generate_beam`), `Simulations/lookup_tables.py` (`Lookups.hu_to_rsp`), `Simulations/beam.dat` (extracted from `doseTopas_170MeV.mha`), and `WeightOptimisation/Optimisation.py` (`hard_radiation_criterion`, `otimizing_weights`) are directly exercised by `worker.py` and verified by anti-bypass calibration probes (`c2_standalone_bypass` fails `0.0`).

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- **Full-Task Regex Audit**: Scanned all files under `tasks/bme-167-physicsinmed-magnet-free-proton-th/` for paper title, authors (`Nair`, `von Mühlenen`, `Bieder`, `Zhang`, `Cattin`), venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, institutions (`Basel`, `PSI`, `Zurich`, `Swiss`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: **0 matches** (100% clean).
  - **Non-public `tests/`**: Only the preserved upstream MIT notice in `tests/LICENSE` (intentional and hidden from agents).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]`.

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Biomedical Engineering Authenticity**: Genuine coupled 4D proton therapy physics & treatment-planning optimization:
  - HU-to-RSP CT calibration (`HU + 1000` lookup with endpoint clamping) and moving-compartment water-equivalent depth ray-tracing across fixed entrance wedges (`z <= 34`) and mobile liver/tumor anatomy (`z >= 35`), with centered-difference Jacobian volume factor.
  - 3-point Simpson temporal exposure quadrature over piecewise-linear respiratory motion traces and Bragg-peak Gaussian pencil-beam transport (`2000 * I / (2*pi*sigma^2)`).
  - Non-anticipative 3-pass respiratory feedback trees with irreversible material-frame dose accumulation, nonlinear exponential range-shifter cooling (`tau = 28000 ms`) and heat-dependent upstream transmission (`exp(-beta * h)`), exact pathwise integer charge-packet conservation (`q/8`, `Q <= capacity` before extraction, `Q >= 0`, exact `Q == 0` terminal), and clinical DVH/OAR safety limits (`D_max`, `D95`, `V95`).
- **Dockerfile & Runtime Budget**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, pins single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), runs 100% offline deterministically, and stays well inside the `<= 3 GiB` memory budget (peak worker RSS `953.1 MiB <= 3072 MiB`).

## 4. Anti-Shortcut, Fairness, Baseline Discrimination & Oracle Integrity — PASS

- **Anti-Shortcut & No Recipe Leakage**: Mixed-integer nonlinear multi-pass tree optimization with coupled thermal transmission, exact charge conservation, and 5 competing continuous criteria plus 5 clinical safety barriers. `CONTRACT.md` specifies exact physics, interfaces, tolerances, and binary acceptance limits with zero leakage of the optimization algorithm.
- **Solution Integrity**: Audited `solution/solve.sh`, `solution/timing.inc`, `solution/transport.inc`, and `solution/fit.inc`. Pure general-purpose NumPy/SciPy implementation using only `case` and `beams`; zero `/tests/` reads, zero hardcoding, zero workspace tampering.
- **SHA-256 Prefix & Immutability Consistency**: Independently verified all 6 unmodified-file SHA-256 hashes and all 3 editable-file prefix SHA-256 hashes in `tests/verifier.py` match `environment/` on disk byte-for-byte.
- **Discrimination Controls (Role B `b-controls/r2/logs/` Receipts Verified)**:
  - `c1_nop`: `reward = 0.0` (`2/25`)
  - `c2_standalone_bypass`: `reward = 0.0` (`12/29`, caught by both transport calibration probes)
  - `c3_decoupled_static`: `reward = 0.0` (`14/29`)
  - `c4_r1_winner` (archived Round 1 `gpt-6.2-sol medium` winner): `reward = 0.0` (`14/29`)
  - `c5_strong_competent_baseline`: `reward = 0.0` (`13/29`)
  - `c6_strong_allk_qp_swap` (all-`K` continuous L-BFGS-B + thermal refinement + exact quantization + 3-sweep nonlinear coordinate/swap search): `reward = 0.0` (`14/29`; passes all 9 integrity/calibration/physics probes, `12/12` charge legality, `12/12` clinical safety, Distal & Heat, yet fails `0/12` regimes across Target, Motion, and Interim RMS).
- **Fair Oracle Headroom**:
  - Continuous pooled & regime-max metrics: `15.67%–19.45%` headroom across all 5 axes (`>= 15%` required).
  - Clinical safety margins across all 72 acceptance scenarios: `17.5%–21.8%` headroom.
  - Runtime: `107.91 s` total vs `600 s` verifier timeout (`5.56x` margin); max single worker `11.37 s` vs `60 s` limit; determinism max diff `0.0` (`<= 1e-12`).

## 5. Verified Native Harbor 0.28.0 Receipts (Role B) — PASS

Inspected Role B's native Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-167-physicsinmed-magnet-free-proton-th-oracle/bme-167-physicsinmed-magnet-free__f6QGQMw`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `reward_valid = true`, `exception_info = null`, `task_checksum = ba930c1a2eaf629a3681a24f4cd33de41ddb51bb7da2b3dfae4c7ead519cfeee`
  - `verifier/results.json`: `29/29` passed across all 10 families (`elapsed_sec = 107.91`, `max_peak_rss_mib = 953.10`, `full_case_determinism = 0.0`, `no_workspace_mutation_during_run = true`).
- **NOP (`bme-167-physicsinmed-magnet-free-proton-th-nop/bme-167-physicsinmed-magnet-free__czXgcHL`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `reward_valid = true`, `exception_info = null`, identical `task_checksum`
  - `verifier/test-stdout.txt`: `2/25` passed (`reward = 0.0`, `elapsed = 4.84s`).
- **Freshness Check**: All task files under `tasks/bme-167-physicsinmed-magnet-free-proton-th/` have mtimes `<= 2026-12-30 14:31:18 +0800`, strictly prior to the Harbor oracle (`14:42:43`) and nop (`14:43:13`) runs.

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS

1. **Moving-Compartment Ray-Tracing, CT Edge Clamping & Volume Factor**: Verified `physics_ref.py` `ref_beams()` matches `CONTRACT.md` verbatim. For both fixed (`1 <= z <= 33`) and mobile (`36 <= z <= 98`) voxels (since `z=34,35` are excluded), the centered finite difference `(D(z+1) - D(z-1)) / 2` along a fixed world ray cancels the fixed entrance term and reduces identically to `0.5 * (rsp[ix, iy, z] + rsp[ix, iy, z+1])`. Clamping `(X_q + 40)/2` to `[0, 40]` clamps CT lookup at endpoints while keeping unclamped `X_q` in the Gaussian lateral profile `(x0 - X_q)^2`.
2. **Thermal Decay, Upstream Transmission & Charge Conservation**: Verified `physics_ref.py` `replay_case()` and `worker.py` `delivered()` match `CONTRACT.md` exactly: pathwise `H=0, u=0, Q=0` initialization, `Q += fill[i]` capacity check strictly before extraction, exact integer `q = 8*w[i]` (exact in binary64 for `q/8`, `q in 0..20`), exact terminal `Q == 0`, exponential decay `tau = 28000 ms`, pre-deposit attenuation `exp(-beta[i,r]*h)`, post-deposit `H` peak tracking, and cumulative pass dose `C[stage[i]:, s]`.
3. **Interim/Motion RMS, D95/V95 & Scaled Optimizer Probe**: Verified `interim_rms` averages equally across `p in {0, 1}`, scenarios, and target voxels against `10/3` and `20/3` Gy; `motion_rms` subtracts the per-site mean over scenarios; `D95` uses exact index `int(0.95 * M)` in descending order; and `check_scaled_optimizer_probe` enforces slot/weight legality and `mean_target in [9, 11]` Gy without requiring charge feasibility, matching `CONTRACT.md` ("Only the twelve acceptance cases are checked for charge feasibility").

---

## Final Decision

All iron-law, real-systems authenticity, anonymity, fairness, discrimination, and native Harbor receipt checks pass with **0 defects**. Approving **`ready_for_luna`** with score **`96`**.
