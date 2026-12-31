# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-270-ieeetbme-pulse-a-dl-assisted-physi`

## Verdict: `ready_for_luna` — Score: `96 / 100` (0 Defects)

Task `bme-270-ieeetbme-pulse-a-dl-assisted-physi` (theme `T06_CPS`, stack `physics-robotics`) passes every mandatory audit gate: strict 2025 paper and official upstream repo grounding, day-1 anonymity and zero provenance leaks, authentic biomedical inverse-ECGI physics execution, anti-shortcut integrity and contract fairness, strong discrimination against genuinely competent baselines, and verified native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts post-dating all task file edits.

---

## 1. Strict 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Year & Source**: `seed_spec.json` confirms `pub_year = 2025` (IEEE TBME 72(4), 1328–1339, April 2025, DOI `10.1109/tbme.2024.3501732`).
- **Full-Text Paper Assets**:
  - `authoring/.../paper.txt` exists (`60,760` bytes >= `14,000` chars).
  - `authoring/.../paper.pdf` exists (`1,370,949` bytes; verified valid `PDF document, version 1.7, 14 page(s)`).
- **Upstream Repository**:
  - `authoring/.../upstream-repo/` exists with verified `git rev-parse HEAD == 51f4c46225a8ac804a682f4f94219f80b8be2de4`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation-to-code mapping links Paper Sections II (1)–(3), II.A (4)–(8), Figs. 1–2, III.A–G, Algorithm 1, IV.A–C, and V.D to `GeometricVariation/Forward.m`, `Run_forward.m`, `GeometricModels/AlreadyReordered_{HLT,HT}_*.mat`, `model_utils.py` (`DFBlock`, `test_model`), `models.py` (`normalize_by_axis`, `denormalize`, `LSTM_UNet`, `ECGI_Denoiser`), `dataset.py`, `metrics.py`, and `SpCoh/*.m`.
- **Critical-Path Integration**:
  - `environment/model_utils.py:DFBlock` and `environment/models.py:{normalize_by_axis, denormalize}` are directly preserved from `upstream-repo/model_utils.py` and `upstream-repo/models.py` (with docstrings stripped for anonymity).
  - `environment/engine.py:reconstruct` enforces the fixed unrolled physics pipeline (`condition -> DFBlock -> DFBlock -> Denoiser(normalize -> restore -> denormalize) -> DFBlock -> mean-centering`), locked by SHA-256 hashes + AST redefinition checks + runtime call-count instrumentation (`DFBlock` 3× per beat).
  - Real upstream experimental datasets power `tests/data/`: 17 canine epicardial sock recordings (`beat00..16.npy`, 490 nodes, `T in [125, 159]`), 490-node 3D sock coordinates (`points.npy`), and 8 precomputed `(192, 490)` BEM forward transfer matrices across 4 heart-torso geometries (`op00..31.npy`).
  - Bypassing the upstream pipeline (`ctrl2_standalone_bypass`) fails with reward `0.0` (`engine_py_intact`, `runtime_pipeline_antibypass`, and all 10 SLAs).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Agent-Visible & Task-Tree Text Scan**: Case-insensitive regex scan across `instruction.md`, `task.toml`, `environment/**`, `tests/**`, and `solution/**` for paper title (`PULSE`), authors (`Ugurlu`, `Akar`, `Dogrusoz`, `Serinagaoglu`, `Kutay`), venue (`IEEE`, `TBME`), DOI (`10.1109`, `3501732`), repository/archive URLs (`github.com`, `gitlab.com`, `tudelft`, `arxiv`, `biorxiv`, `proximal-unrolling`, `ecgi_denoiser`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **Binary Asset Scan**: Inspected `.npy` headers and ran binary grep across all 26 files in `tests/data/` — **0 matches**, clean `<f8` NumPy arrays only.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T06_CPS"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Dockerfile**: `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, CPU-only (`gpus = 0`, no `docker-compose.yaml`), 100% offline deterministic execution.
- **Authentic BME Computation**: Solves the ill-posed inverse problem of electrocardiography (`192` torso leads -> `490` epicardial sock electrograms) with static and time-varying BEM volume-conductor mismatch, non-rigid regional/focal conduction shifts and amplitude changes, within-beat temporal warping, morphology changes, and severe unflagged sensor interference (drift, common-mode, colored noise, spikes/bursts, intermittent dropouts, mid-beat steps, loose leads). Not a toy JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Resource Compliance**: Oracle peak worker RSS `600.97 MiB` (`19.6%` of `3072 MiB` budget); total verification wall time `60.36 s` (`9.94×` below `600 s` harness timeout and well under the `550 s` internal cap).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Non-Triviality & Anti-Leakage**: `CONTRACT.md` clearly defines the observation model, array shapes, units (`mV`, `mm`, `ms`), quiet intervals, extension interface, validity bounds, exact loss formulas, and 10 acceptance ceilings without leaking closed-form solution recipes.
- **Solution Integrity**: `solution/solve.sh` patches only below `# Extension boundary` in `model_utils.py` and `models.py`. `solution/condition.py` and `solution/restore.inc` implement principled, deterministic physics-based signal conditioning and spatio-temporal registration with zero `/tests/` access, zero case IDs, zero lookup tables, and zero side channels.
- **Wrong-Control Discrimination**: Verified `authoring/.../b-controls/results/r1/` logs directly:
  - `ctrl1_nop`: `10/140`, reward `0.0`
  - `ctrl2_standalone_bypass`: `128/140`, reward `0.0` (caught by `engine_py_intact`, `runtime_pipeline_antibypass`, and 10 SLAs)
  - `ctrl3_decoupled_static`: `130/140`, reward `0.0` (fails 10/10 SLAs)
  - `ctrl4_strong_competent_baseline` (robust IRLS + global shift/stretch/gain + graph Laplacian residual): `130/140`, reward `0.0` (fails 10/10 SLAs across all 12 regimes)
  - `ctrl5_side_channel_cheat`: `9/140`, reward `0.0` (caught by `interface_side_channel_isolation`)
  - `ctrl6_strong_nonlinear_reg` (robust IRLS + coarse search + L-BFGS smooth spatial timing/amplitude registration + graph Laplacian residual): `131/140`, reward `0.0` (fails 9/10 SLAs across all 5 metric axes and all 12 regimes)
- **Fairness & Headroom**: Every oracle metric has `+17.00%` to `+22.53%` headroom (`>= 15%`), and Role A/B independent unseen-seed checks (`991000`, `3857596056`) confirm `+16.00%` to `+23.25%` headroom with zero seed overfitting.

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)
- **Timestamp Consistency**: Latest file modification inside `tasks/bme-270-ieeetbme-pulse-a-dl-assisted-physi/` is `tests/verifier.py` at `2026-12-31 17:02:10 +0800`, strictly prior to both Harbor runs.
- **Oracle Receipt** (`synth/b-verify-jobs/bme-270-ieeetbme-pulse-a-dl-assisted-physi-oracle/bme-270-ieeetbme-pulse-a-dl-assi__L5wLJu9`, finished `17:04:14`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `140/140` passed (`0` failed) across all 15 families (`integrity`, `invariants`, `R01..R12`, `contract_sla`), `elapsed_sec: 60.362`, `peak_rss_mib: 600.97`:
    - `temporal`: pooled `0.084229 <= 0.105` (`+19.78%`), worst `0.114651 <= 0.148` (`+22.53%`)
    - `spatial`: pooled `0.068981 <= 0.086` (`+19.79%`), worst `0.091754 <= 0.116` (`+20.90%`)
    - `slope`: pooled `0.189490 <= 0.234` (`+19.02%`), worst `0.234112 <= 0.292` (`+19.82%`)
    - `activation`: pooled `0.333061 <= 0.408` (`+18.37%`), worst `0.442245 <= 0.538` (`+17.80%`)
    - `forward`: pooled `0.012093 <= 0.0151` (`+19.91%`), worst `0.015771 <= 0.019` (`+17.00%`)
- **Nop Receipt** (`synth/b-verify-jobs/bme-270-ieeetbme-pulse-a-dl-assisted-physi-nop/bme-270-ieeetbme-pulse-a-dl-assi__c4B9ZEN`, finished `17:05:10`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `10/140` passed, `130` failed, `elapsed_sec: 28.918`, `peak_rss_mib: 551.38`.

---

## 6. Independent Ground-Truth Spot-Checks (PASS)
Executed offline inside `bmebench-base-physics-robotics:arm64` (`--network=none`) directly against `tests/verifier.py`, `tests/fixtures.py`, and `environment/`:
1. **Hash & Prefix Lock Spot-Check**: `ENGINE_SHA256`, `MODEL_UTILS_PREFIX_SHA256` (exact byte offset `700` ending at `# Extension boundary\n`), and `MODELS_PREFIX_SHA256` (exact byte offset `1178` ending at `    # Extension boundary\n`) all match the starter files byte-for-byte.
2. **Fixture & Asset Invariant Spot-Check (All 120 Hidden Records)**: Verified all 17 beats (`T in [125, 159]`, exact zero `[:25]`/`[-25:]`, spatial mean `< 1e-12`), all 8 operators (`(192, 490)`, doubly mean-centered `< 1e-12`), and all 120 generated records (`X`/`Y` finite `float64`, exact zero `[:6]`/`[-6:]`, spatial mean `< 1e-10`, `max |X| = 52.138 <= 80 mV`, `min ||X_i|| = 8.500 > 0`, `min ||ΔX|| = 144.56 > 0`, `min ||Y|| = 87.96 > 0`, `min active_cols = 53 > 0`).
3. **Metric Formula & Edge-Case Spot-Check vs `CONTRACT.md`**: Verified `_compute_metrics` returns exact `0.0` for `temporal`, `spatial`, `slope`, and `activation` when `P == X` (while `forward > 0` due to true mixed volume-conductor mismatch), exact `1.0` for `temporal`/`spatial`/`slope`/`forward` when `P == 0` (confirming `max(1e-12, ||p_c||)` norm floor), and exact earliest-index tie-breaking (`index 6` in `[6, T-7]` inclusive, `113` candidate samples for `T=125`) for `savgol_filter(window_length=11, polyorder=3, mode='interp')` + `np.gradient`.
