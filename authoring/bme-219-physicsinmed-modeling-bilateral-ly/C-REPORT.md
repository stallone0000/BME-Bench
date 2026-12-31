# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-219-physicsinmed-modeling-bilateral-ly` (Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — PASS
- **Publication Metadata (`seed_spec.json`)**:
  - `pub_year`: `2026` (`Physics in Medicine & Biology`, DOI `10.1088/1361-6560/ae36e2`; preprint `arXiv:2509.24911v1`, 26 Sep 2025).
  - `paper.pdf`: Present on disk, valid PDF v1.7 (`file -L` verified).
  - `paper.txt`: Present on disk, `246,617` bytes (`>= 14,000` chars), full text of *Modeling Bilateral Lymphatic Head and Neck Tumour Progression for Personalized Elective Target Volume Definition*.
- **Official Upstream Repository**:
  - `upstream-repo/` (`https://github.com/lycosystem/lymph`) exists on disk with exact `git rev-parse HEAD == 14f85757f5fbbcd8fdcf7c46496a6f0a9d5c39b4`, matching `seed_spec.json`.
  - `PROVENANCE.md` explicitly maps Paper Sections/Equations (§§2, 3.1, Fig 2, (1)–(2); §3.1 (3)–(4), §3.3.1 (7); §3.2 (5)–(6), §3.2.1, Apps A–B; §§3.3.2–4 (8)–(13); §§4.1–4.4, Apps C–P, §§5.3–4) to concrete upstream files (`src/lymph/graph.py`, `modalities.py`, `utils.py`, `models/unilateral.py`, `models/bilateral.py`, `matrix.py`) and documents Round 1 synthetic extensions.
- **Substantive Source-Code Integration on Critical Path**:
  - `environment/graph.py`: `166/199` substantial lines match `upstream-repo/src/lymph/graph.py` (+ `comp_transition_tensor` from `utils.py`).
  - `environment/modalities.py`: `55/55` substantial lines match `upstream-repo/src/lymph/modalities.py`.
  - `environment/unilateral.py` (563 B immutable prefix) and `environment/bilateral.py` (1027 B immutable prefix) preserve upstream `Unilateral.state_dist`, `Bilateral.state_dist`, and `Bilateral.posterior_state_dist`.
  - `tests/verify_bme219.py` enforces full/prefix SHA-256 digests (`tests/immutable.sha256` verified `4/4` exact match), `/workspace/*.py` realpath module origins, unmodified bytecode signatures of immutable methods, and live `CallAuditor` interception (`standalone_bypass` verified `0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- **Agent-visible surface (`instruction.md`, `task.toml`, `environment/**`)**:
  - `grep` confirmed **0** leaks of paper title, authors (`Moos`, `Holm`, `Haas`, `Ludwig`, `Eriksen`, `Korreman`), venue (`Physics in Medicine`), DOI (`10.1088/1361-6560/ae36e2`), arXiv ID (`2509.24911`), GitHub/GitLab URLs (`lycosystem`, `github.com`), or commit SHA.
  - Upstream MIT attribution is cleanly isolated in `tests/NOTICE` outside `/workspace`.
- **Whole task directory (`tasks/bme-219-physicsinmed-modeling-bilateral-ly/`)**:
  - `grep` confirmed **0** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml`**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate — PASS
- **Container & Runtime (`environment/Dockerfile`)**:
  - Uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2` and `PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline deterministically within `172.73 MiB` peak RSS (`<= 3072 MiB`), `1.54` CPU ratio (`<= 2.35`), and `30.441s` wall time (`19.7x` timeout margin).
- **Authentic Biomedical Engineering Computation**:
  - Couples three genuine BME radiotherapy & imaging physics subproblems on the critical path:
    1. Exact bilateral Bayesian lymphatic drainage inference over 256 joint nodal states across `D` paired parameter draws with incomplete dual-modality observations and 256-mask credible geographic miss risk.
    2. Two-compartment dynamic functional projection reconstruction separating latent functional reserve `F` from transient blood-pool `H` under unknown per-frame affine drift (`gain[t]`, `bias[t]`), narrow washout `[1.9, 2.6]`, detector dropout, Gaussian readout noise, and 12%–23% heavy-tailed isolated + streak artifacts.
    3. Setup-robust bilateral elective nodal inverse planning over discrete masks and continuous shaped-field weights enforcing hard target coverage/hotspot, organ/cord maxima, and non-convex worst-case organ DVH cardinality (`<= 4` of 12 subregions exceeding `volume` across all 3 setups), optimizing 3 organ functional exposures, integral bath, and posterior-weighted quadratic incidental-dose residual burden.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — PASS
- **Anti-Shortcut & No Recipe Leak**:
  - Non-convex coupled inverse problem (bilinear drift + two-compartment robust tomography + non-convex cardinality DVH + discrete mask selection); neither self-fuzzable nor trivially convex.
  - `CONTRACT.md` specifies exact interface, data/physics model, tolerances, and scoring formulas without leaking solver algorithms (no mention of Cauchy IRLS, Gauss-Newton schedule, piecewise-linear epigraph LP, or beam-footprint DVH selection).
  - `solution/solve.sh` and `solution/{infer.inc,assess.inc,planning.py}` are clean and never touch `/tests/`.
- **Ground-Truth Spot-Checks (`tests/verify_bme219.py` & `tests/phantom_gen.py` vs `environment/CONTRACT.md`)**:
  1. **Immutable prefix offsets**: Verified byte `563` of `unilateral.py` ends immediately before `    def evidence(` and byte `1027` of `bilateral.py` ends immediately before `    @staticmethod\n    def assess(`, matching `CONTRACT.md` and `tests/immutable.sha256` byte-for-byte.
  2. **97.5th percentile & strict `< tau`**: `phantom_gen.py:linear_percentile_975` computes `idx = 0.975 * (D - 1)` with exact-index shortcut and linear interpolation, and `verify_bme219.py` checks strict `q975[field_int] < case["tau"]` (tested directly by `B08_percentile_exact_strict` with `D=41, idx=39.0` and `B09_percentile_interp` with `D=40, idx=38.025`). Matches `CONTRACT.md` verbatim.
  3. **Safety tolerances, bit ordering & loss formulas**: Confirmed level `i` uses bit `1 << (7 - i)`, weight bounds `[-1e-7, 1.5 + 1e-7]`, dose limits (`>= 1.0 - 1e-6`, `<= 1.32 + 1e-6`, `<= 0.95 + 1e-6`, `<= 0.65 + 1e-6`, `<= 4` subregions `> volume + 1e-6`), and exact loss definitions (`F*U/(12*K)`, `dot(bath,w)/K`, `sum(p*max(0,1-d_min)^2)/R`) plus all parameter ranges (`D in [1,64]`, `B in [8,192]`, `N in [36,96]`, `gain in [0.45,2.2]`, `bias in [-0.5,0.6]`, `wash in [1.9,2.6]`, `sigma in [0.004,0.011]`) match `CONTRACT.md` with zero discrepancies.
- **Role B Discrimination Controls (independently checked in `b-controls/r1_controls/logs/`)**:
  - `oracle`: `reward=1.0`, `295/295` pass (`0` failed families).
  - `nop`: `reward=0.0`, `3/295` pass (`9` failed families).
  - `standalone_bypass`: `reward=0.0`, `8/295` pass (`8` failed families).
  - `decoupled_no_res`: `reward=0.0`, `288/295` pass (`7` failed families; pooled residual `1.019 > 0.526`).
  - `no_H_sep` (competent baseline without blood-pool separation): `reward=0.0`, `267/295` pass (`7` failed families).
  - `alt_huber` (competent alternating Huber baseline): `reward=0.0`, `263/295` pass (`7` failed families).
  - `convex_dvh` (competent baseline enforcing `U <= volume` on all 12 subregions): `reward=0.0`, `285/295` pass (`7` failed families).
  - `r0_winner` (archived Round-0 winning strategy): `reward=0.0`, `266/295` pass (`8` failed families).

---

## 5. Verified Native Harbor 0.28.0 Receipts — PASS
Inspected Role B's native Harbor 0.28.0 artifacts directly (no redundant re-run needed):
- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-219-physicsinmed-modeling-bilateral-ly-oracle`):
  - `verifier/reward.txt == 1.0`, job & trial `result.json` have `exception_info: null`, `n_errored_trials: 0`.
  - `verifier/results.json`: `295/295` pass across all 10 hidden families (`integrity_and_origins`, `direct_evidence`, `boundary_and_statelessness`, 6 scored regimes × 40 cases + 5 SLAs, `pooled_and_resources`).
  - Runtime `30.441s`, peak RSS `172.73 MiB`, CPU ratio `1.540`.
  - Pooled oracle headrooms: `ipsi_salivary` `0.011467 / 0.0145` (**20.9%**), `contra_salivary` `0.011507 / 0.0145` (**20.6%**), `swallowing` `0.011494 / 0.0145` (**20.7%**), `bath` `1.215956 / 1.535` (**20.8%**), `residual` `0.429623 / 0.526` (**18.3%**); all 30 regime×metric headrooms are `>= 19.2%`.
- **Nop** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-219-physicsinmed-modeling-bilateral-ly-nop`):
  - `verifier/reward.txt == 0.0`, job & trial `result.json` have `exception_info: null`, `n_errored_trials: 0`.
  - `verifier/results.json`: `3/295` pass (`292` fail across 9 families), runtime `8.392s`.

---

## Final Decision
All hard gates, authenticity checks, anonymity scans, contract spot-checks, control discriminations, and Harbor 0.28.0 receipts pass with zero defects. Approved as **`ready_for_luna`** (score **96**).
