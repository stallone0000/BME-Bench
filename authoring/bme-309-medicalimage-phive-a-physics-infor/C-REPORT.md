# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-309-medicalimage-phive-a-physics-infor`

- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)
- **Publication Year & Full Text**:
  - `authoring/bme-309-medicalimage-phive-a-physics-infor/seed_spec.json` specifies `pub_year = 2026` (*Medical Image Analysis*, DOI `10.1016/j.media.2026.104014`; linked Jan 3, 2025 preprint).
  - `paper.pdf`: Valid 12-page PDF (`pdfinfo` verified 12 pages, 4,444,439 bytes, PDF v1.5, title and authors match `seed_spec.json`).
  - `paper.txt`: Present on disk, **48,560 bytes** (799 lines), well above the 14,000-character threshold.
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Explicitly maps paper sections, equations, and figures (§2.1, §2.2.1 Eqs 1–2, §2.2.2 Eqs 3–4, §§2.3.1–2.3.2, §2.3 Eqs 5–6, §3, §4 Table 1 & Figs 2–8) to exact upstream repository files and line ranges (`runs/exp55_cond.json`, `engine.py`, `utils/utils.py`, `Model.py`), clearly documenting scope adaptations (deterministic inverse solver on synthetic 7T MRSI phantoms replacing amortized training).
- **Upstream Repository & Critical-Path Integration**:
  - `upstream-repo/` exists on disk with exact git HEAD `636d95e6c3d190c78462f288f174205a942b36fc` matching `seed_spec.json`.
  - Substantive upstream code is integrated directly on the critical execution path in `environment/core.py` (`ppm2p`, `wighted_var`, `Decoder.{model_decoder, get_model_parameters, lc_met, lc_mm, inputSig}`, `process_ens`, 7T 298.08 MHz / 0.36 ms dwell / 512-sample / 1.8–3.88 ppm crop, `K in {3, 6, 9, 12}` baseline knots).
  - Verified `tests/fixed/core.py` and `tests/fixed/interface.py` are byte-for-byte identical (`diff -u` clean) to `environment/core.py` and `environment/interface.py`, and `STARTER_MODEL_SHA256` matches `environment/Model.py` (`a9c49673ee57c44c17844d56c5486cf980e10f9e03b28840c1aba47e49a7e90a`).
  - Anti-bypass enforcement verified in `tests/worker.py` + `tests/grade.py` (`issubclass(Model.Encoder_Model, core.Decoder)`, runtime instantiation counter on `core.Decoder.__new__`, `model_py_extended` hash check); Role B proved `ctrl2_bypass = 0.0` (48/128 checks).

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Regex sweep for paper title, all 8 author surnames, venue, DOI (`10.1016`, `104014`), preprint ID (`25319930`, `medrxiv`, `arxiv`, `biorxiv`), `phive`, `github`/`gitlab` URLs: **0 matches**.
  - `environment/LICENSE` retains upstream's anonymous `Copyright (c) 2024 [Your Name]` notice verbatim.
- **Full Task Directory (`tasks/bme-309-medicalimage-phive-a-physics-infor/**`)**:
  - Regex sweep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- **`task.toml` Compliance**:
  - `author_name = "BME-Bench"`, `category = "T01_BSP"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no `[verifier.environment]`** section.

---

## 3. Real-BME-Systems Authenticity Audit (PASS)
- **Authentic Biomedical Engineering Computation**:
  - Genuine 7T `1H-MRSI` brain metabolite spectroscopic imaging inverse problem: 512-sample complex FID multiplet physics at 298.08 MHz (`tCr, tNAA, Glx, tCho, mIns, Tau, GSH` + broad macromolecular signal `MM`), field distortions `(f, d, p)`, unknown patch-shared natural cubic B-spline baseline complexity `K in {3, 6, 9, 12}`, 2D 16×16 spatial tissue heterogeneity (`GM`, `focal`, `WM = 1 - GM - focal`), receive coil sensitivity gain `[0.7, 1.3]`, heteroscedastic thermal noise, sparse bilateral gross outlier spikes/bursts, and calibrated epistemic+aleatoric ensemble uncertainty scored by Gaussian CRPS.
- **Container & Execution Constraints**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, and stays far under the 3 GiB RAM cap (oracle peak RSS **607.8 MiB <= 3072 MiB**).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **Non-Triviality & No Recipe Leak**:
  - `environment/CONTRACT.md` specifies exact forward conventions, input/output schemas, physical bounds, and scoring metrics without leaking the inverse algorithm recipe (no mention of GP spatial kernels, block-preconditioned CG, or IRLS weights).
  - 9,216 voxel spectra across 12 distinct hidden regimes × 3 patches (36 graded 16×16 patches) cannot be shortcut by self-fuzzing or trivial per-voxel fitting.
- **100% Contract Fairness**:
  - Every verified invariant (row/column layout, non-periodic edges, negative-sign unnormalized DFT, `fftshift`, real crop `301..414`, `spline_matrix(K)`, physical bounds, zero-padding, ensemble moment reduction, all 6 metric formulas, pooled & per-regime ceilings, determinism, 0 stdout bytes, 0 child processes, `<= 3 GiB`, `<= 580s` watchdog, clean exit `<= 10s`) is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
- **Competent Baseline Discrimination**:
  - Audited `authoring/bme-309-medicalimage-phive-a-physics-infor/b-controls/ctrl4_strong_baseline/Model.py`: verified it is a genuinely competent 2-step classical solver (coarse-to-fine variable-projection + damped Gauss-Newton with Huber IRLS, BIC selection across `K in {3,6,9,12}`, tissue regression + 2D Gaussian spatial smoothing + ridge-regularized refit + full Gauss-Newton Laplace variance).
  - Role B confirmed 4/4 wrong controls fail `0.0`: `nop` (49/128), `ctrl2_bypass` (48/128), `ctrl3_pervoxel` (50/128), and `ctrl4_strong_baseline` (52/128, failing all 12 hidden regimes and all 6 pooled SLAs).
- **Oracle Cleanliness**:
  - Audited `solution/solve.sh`, `solution/fit.py`, and `solution/panel.py`: clean spatial-spectral GP empirical Bayes + robust IRLS + AIC K-selection solver; reads only input arrays and public `core.py`; zero `/tests/` access; deterministic (`max_abs_diff = 0.000e+00`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Needed)
Inspected the actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-309-medicalimage-phive-a-physics-infor-oracle/bme-309-medicalimage-phive-a-phy__uJugH8e`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: **`128 / 128` passed**, `0` failed families, `runtime_sec = 87.64 s` (6.8× below 600 s verifier timeout), `peak_rss_mib = 607.79 MiB` (`<= 3072 MiB`), `stdout_bytes = 0`, `spawned_children = false`, `determinism_and_statelessness: max_abs_diff = 0.000e+00`.
  - **Pooled Oracle Headroom** (all 6 metrics comfortably `>= 15%`):
    - Amplitude: `0.037207 <= 0.0487` (**23.60%**)
    - Ratio: `0.046984 <= 0.0600` (**21.69%**)
    - Field: `0.193630 <= 0.2580` (**24.95%**)
    - Background: `0.241868 <= 0.2950` (**18.01%**)
    - Spectrum: `0.275226 <= 0.3290` (**16.34%**)
    - Uncertainty: `0.019817 <= 0.0260` (**23.78%**)
  - *Note*: Among all 72 individual regime×metric cells, the tightest cell is `compound_pathology_k12` Background (`0.3261 <= 0.3580`, 8.9% headroom); all other worst-regime metrics range from 15.3% to 22.7%, and all 6 pooled metrics sit cleanly in 16.3%–25.0%.
- **NOP (`bme-309-medicalimage-phive-a-physics-infor-nop/bme-309-medicalimage-phive-a-phy__QFEnRTq`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: **`49 / 128` passed**, `14 / 15` families failed, `runtime_sec = 5.39 s`, `peak_rss_mib = 529.2 MiB`.

---

## 6. Independent Ground-Truth Spot-Checks (PASS)
Executed an independent Python verification script inside `bmebench-base-neuro-signal:arm64` (`--network none`, read-only mount):
1. **Forward Physics & Crop Convention (`CONTRACT.md` vs `core.Decoder.components`)**: Verified `P1 = 301`, `P2 = 415`, `L = 114` (`3.8810..1.8242 ppm`) and compared `core.Decoder(6).components(z)` against an independent NumPy implementation of the exact `CONTRACT.md` negative-sign unnormalized DFT + `fftshift` + real crop + natural cubic spline equation: `max_abs_diff(M) = 5.68e-14`, `max_abs_diff(B) = 7.11e-15`, `max_abs_diff(C) = 0.0`.
2. **Gaussian CRPS & Background RMS (`CONTRACT.md` vs `tests/grade.py`)**: Verified `grade.py`'s CRPS formula matches the closed-form analytical Gaussian CRPS (`scipy.stats.norm`) to `2.22e-16`, and `grade.py`'s stacked Background RMS matches `sqrt(mean(stack([dB, dC])**2))` to `0.0`.
3. **Ensemble Moment Aggregation (`CONTRACT.md` vs `interface.decode`)**: Verified weighted mean + `sqrt(aleatoric + weighted_population_var)` matches `CONTRACT.md` to `0.0`.
4. **Hidden Phantom Bounds Compliance (`tests/phantom.py` vs `CONTRACT.md` & `interface.validate`)**: Generated all 36 hidden 16×16 patches across all 12 regimes and confirmed every patch strictly satisfies finite float64 arrays, tissue nonnegativity & sum `<= 1`, gain in `[0.7, 1.3]`, positive `sigma`, and `interface.validate(z_true)`.
