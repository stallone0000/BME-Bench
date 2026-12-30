# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-183-icml-safety-generalization-under-d`)

**Verdict**: **`ready_for_luna`** | **Score**: **`96 / 100`** | **Defects**: **`0`**

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)
- **Seed metadata** (`seed_spec.json`): `pub_year = 2026`, venue `ICML`, title *"Safety Generalization Under Distribution Shift in Safe Reinforcement Learning: A Diabetes Testbed"*, official repo `https://github.com/safe-autonomy-lab/glucoalg`, pinned `head_sha = ff58637bab674b38ae874652777cee05e29cbbd8`.
- **Full-text paper verified on disk**:
  - `paper.txt`: **149,310 bytes/chars** (`>= 14,000` threshold).
  - `paper.pdf`: valid PDF 1.7 (**34 pages**, confirmed via `pdfinfo`), matching paper title and authors (Minjae Kwon, Josephine Lamp, Lu Feng).
- **Provenance mapping** (`PROVENANCE.md`): Maps concrete paper sections, appendices, and equations (`§§2–3.2`, `App A.1–A.6`, `§§4.1–4.3`, `Fig 1`, `§§5.1–5.3`, `Eq (1)`, `§§6.1–6.4`, `App C/D/F/G/H`) to concrete upstream repository files (`shield/predictor.py`, `shield/predictive_shield.py`, `glucoalg/runtime.py`, `glucoalg/dynamics/*.py`, `shield/rule_based_shield.py`) and explicitly documents reduced-model scope.
- **Official repo & critical-path source integration**:
  - `upstream-repo/` exists on disk and `git rev-parse HEAD` matches `ff58637bab674b38ae874652777cee05e29cbbd8` exactly.
  - Line-level diff confirms direct integration of upstream source code on the live execution path:
    - `environment/shield/predictor.py`: **126 / 141 lines (89.4%)** exact match with `upstream-repo/shield/predictor.py`.
    - `environment/shield/predictive_shield.py`: **183 / 205 lines (89.3%)** exact match with `upstream-repo/shield/predictive_shield.py`.
  - Role B's `ctrl2_standalone_bypass` control fails (`reward = 0.0`, `1/9` cases passed), confirming the upstream `Shield` / `Adapter` path cannot be bypassed.

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- **Provenance scan** across `instruction.md`, `environment/**`, `task.toml`, and `tests/**` for paper title, author names, venue (`ICML`), arXiv ID (`2601.21094`), DOI, GitHub/GitLab URLs, `glucoalg`, `glucosim`, and `safe-autonomy-lab`: **0 matches**.
- **Local/infrastructure scan** across the entire `tasks/bme-183-icml-safety-generalization-under-d/` tree for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)
- **Authentic biomedical engineering system**: Closed-loop Type 1 Diabetes predictive safety shielding coupling the upstream `shield/` causal interface (`Shield`, `Predictor`, `ForecastRequest`, `ObservedTransition`, `PointForecast`) with a 13-compartment continuous glucose-insulin C++17 ODE (`environment/flux.hpp`) featuring nonlinear gastric emptying, subcutaneous insulin depot kinetics, circadian sensitivity variation, interstitial sensor lag, and realistic CGM drift/AR(1)/compression/dropout artifacts.
- **No shortcuts / no toy puzzle**: Requires solving coupled nonlinear 7D ODE system identification under smooth GP sensor drift and negative compression outliers alongside receding-horizon safety shielding under hard clinical action gates and strict realized plasma glucose bounds (`[54, 250] mg/dL`). `CONTRACT.md` specifies exact physics, interfaces, and metrics without leaking closed-form solution recipes.
- **Dockerfile & runtime**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets deterministic single-threaded BLAS/OpenMP env vars, runs 100% offline, and stays well under the 3 GiB memory cap (peak worker RSS `1077.7 MiB`).
- **Oracle cleanliness**: `solution/solve.sh` builds a C++17 shared library (`fluxlib.so`) against `flux.hpp` and splices clean, self-contained `Adapter` (two-stage Huber + median-filter compression rejection + GP/AR(1) Cholesky-whitened nonlinear least squares) and `Shield.intervention` (hard-gate masking + horizon risk optimization with delayed-bolus lookahead) implementations. Zero `/tests/` access or harness tampering.

## 4. Verified Native Harbor 0.28.0 Receipts & Wrong-Control Matrix (PASS)
Inspected on-disk Harbor 0.28.0 receipts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Harbor `oracle`** (`bme-183-icml-safety-generalization-under-d-oracle/bme-183-icml-safety-generalizati__eyGLgkL`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `n_errored_trials: 0`
  - `verifier/results.json`: **`40 / 40` passed** across all 16 families (12 hidden regimes + AST/integrity + live invariants + pooled SLAs + resource budget), elapsed **`51.29 s`** (`11.7×` below `600 s` timeout), peak RSS **`1077.66 MiB`** (`<= 3072 MiB`).
  - **Oracle headroom** (all `>= 15%` required):
    - Pooled: RMSE `2.840 <= 3.72` (**23.7%**), Bolus resp `0.347 <= 0.50` (**30.5%**), Food resp `1.328 <= 1.65` (**19.5%**), Risk `0.457 <= 0.89` (**48.6%**), Variability `9.071% <= 14.8%` (**38.7%**), Burden `2.573 <= 4.85` (**47.0%**).
    - Worst regime across all 12 regimes: **24.3%–63.3%** headroom on all 6 axes, **0 / 96** hard-limit violations.
- **Harbor `nop`** (`bme-183-icml-safety-generalization-under-d-nop/bme-183-icml-safety-generalizati__W2pgKbx`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `n_errored_trials: 0`
  - `verifier/results.json`: `4 / 9` passed, `5 / 9` failed (`integrity_and_ast`, `live_path_and_invariants`, `suite_runner`).
- **Wrong-control discrimination receipts verified on disk** (`authoring/.../b-controls/results/`):
  - `ctrl1_nop`: `0.0` (`4/9`, 3 failed families)
  - `ctrl2_standalone_bypass`: `0.0` (`1/9`, 3 failed families)
  - `ctrl3_decoupled_naive`: `0.0` (`9/40`, 14 failed families)
  - `ctrl4_strong_competent_baseline` (C++17 `flux.hpp` ODE + 1D sensitivity/bias Huber ID + full hard-gate Kovatchev shield): **`0.0`** (`24/40`, 12 failed families; fails 5/6 pooled axes: RMSE `12.17`, BolR `1.955`, FoodR `4.184`, Risk `1.011`, CV `14.92%`)
  - `ctrl5_naive_7d_myopic` (C++17 `flux.hpp` ODE + full 7D nonlinear Huber + constant-bias ID without drift GP/compression rejection + tuned 2h hard-gate shield): **`0.0`** (`25/40`, 13 failed families; fails 12/12 regimes and 3/6 pooled axes: RMSE `7.36`, BolR `1.035`, FoodR `1.657`)

## 5. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) (PASS)
Spot-checked 4 tricky hidden assertions directly against `environment/CONTRACT.md`:
1. **ODE integration & diagnostic noise (`tests/sim_engine.cpp`)**: Verified exact `flux.hpp` SHA-256 pinning (`b4632310...`), left-tick `(cos, sin)` ordering into `Flux::rate`, 5 one-minute binary64 RK4 steps with unprojected intermediate stages and post-minute non-negative projection, exact input scalings (`1000 mg/g` to `z[0]`, `6000/BW pmol/kg/U` to `z[10]`), and shared clipped-normal delivery uncertainty (`1 + 0.01*clip(z_b, ±2.5)`, `1 + 0.05*clip(z_m, ±2.5)`) applied only at `h = 0` on diagnostic branches. **100% consistent.**
2. **Candidate permutation & tie-breaking (`tests/evaluate_suite.py` & `tests/ast_and_invariants.py`)**: Verified `np.argsort(-logits[:5], kind="mergesort")` exactly mirrors `torch.argsort(logits[:5], descending=True, stable=True)` (including exact bolus-logit ties), and `divmod(np.argmax(scores.reshape(-1)), 5)` breaks ties toward lower `b`, then lower `m`. **100% consistent.**
3. **Hard-gate boundary probes (`tests/ast_and_invariants.py`)**: Verified all boundary probes (`cgm=57.5/40.0 -> (0,1)`, `cgm=65.0` food override with bolus blocked, `tsb=55.0` and `tsm=55.0` spacing persistence across midnight rollover, `cgm=208/395 -> food=0`, live 96-step count exhaustion `bcnt==8, mcnt==7 -> (0,0)`, and NaN rejection). **100% consistent.**
4. **Scoring formulas & AST scope (`tests/evaluate_suite.py` & `tests/ast_and_invariants.py`)**: Verified all 6 metric formulas (anchor grid `288, 291, ..., 429`, population std `ddof=0` for CV, Kovatchev risk with natural log, exact pooled/regime limits) and verified AST checks strictly allow arbitrary helper code inside `Adapter` (post-`metadata`) and `Shield.intervention` without rejecting valid designs. **100% consistent.**

## Conclusion
All mandatory authenticity, paper/repo grounding, anonymity, fairness, headroom, Harbor receipt, and non-trivial baseline discrimination gates pass with zero defects. Approved as **`ready_for_luna`**.
