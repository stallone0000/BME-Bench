# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-131-physicsinmed-dp-mdm-detail-preserv`

**Verdict**: `ready_for_luna`  
**Score**: `98 / 100`  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (Physics in Medicine & Biology 70(11), 115004; DOI `10.1088/1361-6560/add83a`), within the required `2025–2026` window.
- **Full-Text Paper Artifacts on Disk**:
  - `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/paper.pdf`: exists (`10,979,108` bytes, valid `PDF document, version 1.7`).
  - `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/paper.txt`: exists (`58,668` characters, well above the `14,000`-character floor).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/algorithm table mapping Manuscript Sections II.A–VI, Equations (1)–(18), and Algorithm 1 to exact upstream repository files and line ranges (`SAKE.py:14–63,112–159`, `sampling.py:70–78,240–278,306–394,405–425,493–562,625–875`, `sde_lib.py`, `datasets.py`, `losses.py`, `models/ncsnpp.py`, `PCsampling_demo_DPMDM.py`), while transparently demarcating benchmark-specific multi-echo chemical-shift, affine drift, and interference extensions.
- **Upstream Repository Verification (`upstream-repo/`)**:
  - Exists on disk; `git -C upstream-repo rev-parse HEAD` = `e0e75f339a18a28b091567a19b4bd4ad9fdbd533`, matching `seed_spec.json` `head_sha` byte-for-byte.
  - **Substantive Critical-Path Integration**: Verified direct extraction and integration of `upstream-repo/SAKE.py:14–63` into `environment/physics.py` (`fft2c`, `ifft2c`, `im2row`, `row2im` with Fortran ordering and restored `ifftshift`), structured low-rank SVD projection into `environment/SAKE.py:project`, frequency weighting and discrete VE Predictor-Corrector mean updates (`sampling.py:70–78,240–278,360–393`) into `environment/sampling.py` (`k2wgt`, `wgt2k`, `pc_mean`), and multi-stage schedule orchestration into `environment/engine.py`.
  - Confirmed `standalone-bypass` (`control2_bypass`) fails with `reward = 0.0` (caught at runtime by `worker.py` bytecode/identity anti-monkey-patch checks).

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Executed case-insensitive grep across the entire `tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/` tree for paper title/acronyms, all author names, institution/venue, DOI, arXiv/PubMed IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and upstream model identifiers: **0 matches**.
- Verified `environment/NOTICE` preserves the non-commercial use limitation and anonymous 2025 copyright notice without identifying the institution or authors; `environment/LICENSE` is standard Apache 2.0.
- Verified `task.toml` specifies `author_name = "BME-Bench"` and contains no `[verifier.environment]` block.
- Verified no stray `__pycache__` or `.pyc` files exist anywhere inside `tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/`.

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)
- **Authentic Biomedical Imaging Computation**: Implements real multi-coil MRI k-space reconstruction physics combining orthonormal sensitivity-encoded 2D DFTs, SAKE structured low-rank 3×3 calibration patch projection, a 25-level 3-stage frequency-windowed VE Predictor-Corrector diffusion engine, four-echo chemical-shift water/fat interference with spatially varying $R_2^*$ decay and wrapping $B_0$ off-resonance (up to ±146 Hz), affine multi-shot phase/position drift with central navigators, and unflagged clustered multi-bin/multi-coil RF interference. Neither an offline JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Dockerfile & Runtime Configuration**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-imaging-gpu:arm64`, retains default root user, and sets `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.
  - `task.toml` sets `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0` (CPU-only offline deterministic execution; no GPU compose file needed).
  - Peak resource usage verified from Harbor oracle receipt: worker peak RSS `219.43 MiB`, container peak working set `382.49 MiB` — well within the `<= 3 GiB` (`3072 MiB`) limit.

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit (PASS)
- **No Algorithm Leakage**: `CONTRACT.md` specifies the signal equations, coordinate conventions, fixed transition math, interfaces, and scoring formulas without disclosing oracle algorithmic recipes (multi-candidate Chebyshev/MST 2D phase unwrapping, variable projection, edge-preserving diffusion, or IRLS weights).
- **`solution/solve.sh` Audit**: Clean 7-line script that truncates `sampling.py` and `SAKE.py` after `# Editable implementation below` and appends `/solution/sampling.inc` and `/solution/SAKE.inc`. No `/tests/` access, no disk output, no monkey-patching.
- **Wrong-Control Discrimination Matrix (Verified from `b-controls/runs/*/logs/results.json` & Harbor `nop`)**:
  - `nop` (Harbor): `reward = 0.0` (`33/62` passed; fails all 4 protocols + pooled).
  - `control2_bypass` (runtime monkey-patch of `engine.pc_mean`): `reward = 0.0` (`8/62` passed; blocked by anti-bypass guard).
  - `control3_decoupled` (navigator-only, `gain=1`, decoupled): `reward = 0.0` (`33/62` passed; fails all 4 protocols + pooled).
  - `control4_strong_baseline` (inverse-variance CG-SENSE + nav-init per-echo IRLS shot calibration + MAD outlier rejection): `reward = 0.0` (`33/62` passed; `0/24` trains, `0/5` pooled).
  - `control5_affine_cgsense` (Control 4 + joint affine multi-echo shot calibration): `reward = 0.0` (`33/62` passed; `0/24` trains, `0/5` pooled).
  - `control6_r0_strategy` (archived Round-0 winning strategy adapted to Round 1: joint CG-SENSE + affine calibration + outlier rejection + Huber-TV + air suppression): `reward = 0.0` (`34/62` passed; `0/24` trains, fails `4/5` pooled metrics and all 4 protocols).
- **Oracle Headroom**: Every continuous SLA across all 25 thresholds has `>= 20.76%` oracle headroom (binding axis `Periodic Detail`: `0.007694` vs `0.00971`, `+20.76%`; binding pooled axis `Pooled Detail`: `0.0061494` vs `0.00840`, `+26.79%`). Verifier wall time is `46.587s` against `600s` budget (`12.9×` headroom).

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Redundant Re-Run)
Verified directly on disk in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle Trial (`bme-131-physicsinmed-dp-mdm-detail-preserv-oracle/bme-131-physicsinmed-dp-mdm-deta__ZgutvyT`)**:
  - Ran `2026-12-30T00:09:27Z`–`00:10:31Z` (strictly after the latest modifications to `solution/` and `tests/`).
  - `verifier/reward.txt` = `1.0`.
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`.
  - `verifier/results.json`: `62 / 62` checks passed across all 7 families (`integrity_and_contract` 29/29, `determinism_and_resources` 4/4, `protocol_staggered` 6/6, `protocol_periodic` 6/6, `protocol_late` 6/6, `protocol_bursts` 6/6, `pooled_quality` 5/5), `trains_evaluated: 24`, `replay_exact: true`, `elapsed_sec: 46.587`, `max_worker_rss_mib: 219.43`, `peak_working_set_mib: 382.49`.
- **Nop Trial (`bme-131-physicsinmed-dp-mdm-detail-preserv-nop/bme-131-physicsinmed-dp-mdm-deta__afob6Rb`)**:
  - Ran `2026-12-30T00:10:40Z`–`00:11:26Z`.
  - `verifier/reward.txt` = `0.0`.
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`.
  - `verifier/results.json`: `33 / 62` passed (`0 / 29` quality checks), `trains_evaluated: 24`, `elapsed_sec: 28.108`.

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md` (PASS)
1. **Immutable Module & Prefix Hashes (`tests/run_verifier.py` vs `environment/`)**: Independently recomputed SHA-256 digests of `engine.py` (`fad98f21...`), `physics.py` (`8aaa66f0...`), `sampling.py[:1278]` (`4a2fb60b...`), and `SAKE.py[:624]` (`f375e751...`). Exact 4/4 match through `# Editable implementation below\n`.
2. **All 25 Thresholds & Metric Formulas (`tests/workloads.py:LIMITS`, `evaluate_metrics` vs `CONTRACT.md`)**:
   - All 25 pooled and per-protocol limits in `LIMITS` match `CONTRACT.md` verbatim.
   - `Detail` (`gaussian_laplace` on each echo magnitude with `sigma=0.85, mode="reflect", truncate=4.0`), `Unseen` (`shot == -1`), `Decay` (`abs(X[0]) >= 0.2`, `log(max(|V0|,1e-6)/max(|V3|,1e-6))`), `Calibration` (`sqrt(E^2 + J^2/2)` with `J` un-wrapped over all echoes, nonreference shots `s >= 1`, entire `(H,W)` grid), and `Inlier` (`(shot >= 0) & (~outlier_mask)` including central reference) match `CONTRACT.md` in double precision after `complex64`/`float64` conversion.
3. **Schedule Instrumentation & Bounds (`tests/worker.py` vs `CONTRACT.md` & `environment/engine.py`)**: Direct-caller frame check (`sys._getframe(1).f_code is reconstruct_code`) enforces exact `4` `SAKE.project`, `600` `Prior.estimate`, `600` `pc_mean`, and `600` `Receiver.update` calls in exact `(step, stage, correct, echo)` order, zero-row reference `p[0] == 0`, bounds `|p| <= [1.5, 2.0, 2.0]`, `gain in [0, 1]`, ordinary `np.ndarray` numeric outputs, and immutable inputs.

---

## Final Decision
All hard-reject gates, real-systems authenticity checks, anonymity audits, wrong-control discrimination requirements (including Round-0 winning strategy failure), ground-truth spot-checks, and native Harbor 0.28.0 receipts pass with zero defects. Approved as **`ready_for_luna`** (`score = 98`).
