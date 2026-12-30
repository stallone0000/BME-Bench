# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2) — `bme-168-miccai-tfusoperator-operator-learn`

**Verdict**: `ready_for_luna`  
**Audit Score**: `99 / 100`  
**Defects**: `0`  
**Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-168-miccai-tfusoperator-operator-learn`  
**Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-168-miccai-tfusoperator-operator-learn`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **Publication Year & Source**: `seed_spec.json` confirms `pub_year = 2026`, venue `MICCAI` (Workshop on Digital Twin for Healthcare at MICCAI 2026, arXiv:2608.01839v1, 3 Aug 2026), official repo `https://github.com/cmme-lab/tfusoperator`.
- **Full-Text Artifacts on Disk**:
  - `paper.pdf`: valid PDF document (`version 1.7`, `1,192,430` bytes, 10 pages; symlinked from prefetched archive).
  - `paper.txt`: `27,413` bytes (`>= 14,000` chars requirement), full text present on disk.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping of paper sections/equations/figures/tables (§2.1 Eq 1, §2.2, §2.3 Eqs 2–7 & Fig 1, §3.1–3.2 Table 1 & Fig 2, §4–5) to exact upstream repo paths and symbols (`dataset.py`, `models/{model,encoder,conditioning,latent_processor,decoder}.py`, `train.py`, `utils.py`), plus explicit Round 2 engineering boundary documenting the benchmark-designed bench extensions.
- **Official Repository & Critical-Path Integration**:
  - `upstream-repo/` verified on disk at exact `head_sha = a51acc7c6f0e2626703f02bf4137d1ce3daa30f2` (`git rev-parse HEAD`).
  - All five upstream neural operator architecture modules (`conditioning.py`, `latent_processor.py`, `encoder.py`, `decoder.py`, `model.py`) are integrated directly into `environment/models/` with `# Extension point` hooks appended below the verified frozen prefixes.
  - Frozen `FieldModel` + `bank.f32` (`375,920` bytes, `93,980` float32 parameters) executes on the critical path for all 304 hidden sessions, enforced via SHA-256 integrity checks and isolated reference forward verification (`max_frame_err <= 2e-6`, `max_carrier_err <= 3e-6 MPa`, `max_compound_err <= 5e-6 MPa`). Role B's `c2_standalone_bypass` fails decisively (`reward = 0.0`, `8/42`, all 8 families failed).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Case-insensitive grep confirms **ZERO** leaks of paper title (`tFUSOperator`, `Digital Twin`), author names (`Minjee Seo`, `Haris Ghafoor`, `Minju Seol`, `Seonaeng Cho`, `Kyungho Yoon`), venue (`MICCAI`), DOI, arXiv/bioRxiv ID (`2608.01839`), or GitHub/GitLab URLs.
  - `environment/models/LICENSE` retains only the standard MIT copyright notice (`Copyright (c) 2026 CMME Lab`) required for license compliance, with zero paper title, author names, venue, arXiv ID, or repository URL.
  - No task-root `README.md` exists.
- **Full Task Directory (`tasks/bme-168-miccai-tfusoperator-operator-learn/`, including `tests/` and binary `bank.f32`)**:
  - Confirmed **ZERO** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Binary substring scan on `environment/bank.f32` (`375,920` bytes) confirms zero leak tokens.
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Biomedical Engineering Computation**: End-to-end closed-loop 3D transcranial focused ultrasound (tFUS) phased-array neural-operator calibration, multi-modal sensing, and causal thermal-feedback reconstruction:
  1. 3D skull and focal ROI patch-coordinate registration (`DualEncoder.frames`) driving the frozen dual-encoder / DiT-conditioned latent processor / focal-query decoder neural operator (`FieldModel` + `bank.f32`);
  2. Multi-band (250/400/500 kHz) acoustic carrier synthesis (`Decoder.carriers`, `c_0 = 1.5 mm/µs`) and coherent 3D pressure compounding (`Decoder.compound`);
  3. Magnitude-only multi-band commissioning (`epoch = 0`) under multi-cycle delay wrapping, circular 7-slot burst trigger slips, affine electronics baseline drift, and adjacent impulse-pair corruption;
  4. Closed-loop viscoelastic coupling-pad state-space tracking (`z_e, c_e`, 9-hypothesis discrete `shocks`) fusing lagging partial-transition hydrophone scans (`fraction`, `lag`, circular slip, affine baseline, adjacent impulse pairs) with phase-wrapped 8-path optical bridge interferometry (`J`, `pitch`, per-epoch unknown common piston offset `o`);
  5. Conservative 3-substep 3D finite-volume thermal diffusion and cooling (`C`, `alpha`, face `conductance`, `retain`) driving nonlinear `tanh`-saturated electronic controller servo trims (`R_e = G tanh((W vec(Theta_e)) / 0.55 K)`) across 9 causally streamed blocks.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-thread CPU environment variables (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically on CPU.
  - Harbor oracle peak RSS is `578.66 MiB` (`<= 3072 MiB` budget), `0` VRAM, `0` spawned child processes, and runtime `53.50 s` (`10.1x` margin inside the `540 s` processing deadline / `11.2x` inside `600 s` Harbor timeout).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **Non-Triviality & Zero Recipe Leak**: `CONTRACT.md` states every physical law, interface signature, array convention, measurement corruption model, causal streaming rule, metric definition, and all 30 ceilings cleanly without leaking solver algorithms (no mention of spectral initialization, pairwise multi-frequency unwrapping consensus, rank-2 residual-maker deletion banks, difference-space lattice MAP fusion, or branch-pruned Gauss-Newton/Kalman filtering).
- **Oracle Integrity (`solution/`)**: `solve.sh` only copies `inverse.py` and appends `encoder.inc`, `model.inc`, and `decoder.inc` below `    # Extension point` in `models/{encoder,model,decoder}.py`. Zero inspection of `/tests/`, zero hardcoded answers or hidden seeds.
- **Independent Discrimination Controls Verified on Disk (`authoring/.../b-controls/r2/out_*`)**:
  - `c1_nop` (native Harbor `nop`): `reward = 0.0` (`3/4`, `NotImplementedError` in `DualEncoder.frames`)
  - `c2_standalone_bypass`: `reward = 0.0` (`8/42`, fails all 8 families; caught by `integrity_and_antibypass` & `operator_and_physical_invariants`)
  - `c3_decoupled_static`: `reward = 0.0` (`11/42`, early-stopped at 64 sessions, `Pooled Tracking = 0.378227`)
  - `c4_strong_no_optical` (full commissioning + thermal `R_e` + 9-shock hydrophone, no optical bridge): `reward = 0.0` (`11/42`, early-stopped at 216 sessions, `Pooled Tracking = 0.026935`)
  - `c5_strong_no_hydro` (full commissioning + thermal `R_e` + 9-shock wrapped optical bridge, no hydrophone): `reward = 0.0` (`11/42`, early-stopped at 248 sessions, `Pooled Tracking = 0.034043`)
  - `c6_strong_ekf_no_shocks` (full commissioning + thermal `R_e` + joint hydrophone & optical bridge, Gaussian EKF omitting 9-shock discrete transitions): `reward = 0.0` (`11/42`, early-stopped at 84 sessions, `Pooled Tracking = 0.081127`)
  - `c7_archived_r1_winner` (archived Round-1 winning `gpt-6.2-sol medium` strategy): `reward = 0.0` (`11/42`, early-stopped at 64 sessions, `Pooled Tracking = 0.275265`, fails all 4 regimes + pooled + replay)
  - `c8_strong_local_unwrap` (full commissioning + thermal + 9-shocks + hydrophone + optical bridge, local prior unwrapping before hydrophone): `reward = 0.0` (`41/42`, 304 sessions, fails `regime_dropout.dropout_tracking`)
  - `independent_b_ref_full` (independent Role B solver written solely from `CONTRACT.md`): `reward = 1.0` (`42/42`, `Pooled Commission = 0.006456`, `Pooled Tracking = 0.012943`)
- **Fair Oracle Headroom**: Independently verified across all 30 continuous SLA ceilings in Harbor `oracle/verifier/results.json`:
  - Minimum headroom: **`+16.07%`** (`memory_tracking`: `0.012922 <= 0.015396`)
  - Second minimum: **`+18.38%`** (`oblique_commission`: `0.006352 <= 0.007782`)
  - Pooled binding axes: `pooled_commission` **`+18.65%`** (`0.006440 <= 0.007916`), `pooled_tracking` **`+21.70%`** (`0.012998 <= 0.016601`)
  - Maximum headroom: **`+50.94%`** (`oblique_half_max`: `0.005883 <= 0.011991`)
  - **0 metrics below 15% headroom**.

---

## 5. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`) (PASS)
1. **Frozen & Editable-Prefix SHA-256 Digests**: Independently hashed all 10 `FROZEN_FILES` and all 3 `EDITABLE_PREFIXES` (each verified to terminate with exact `    # Extension point\n`) in `tasks/bme-168-miccai-tfusoperator-operator-learn/environment/` — **13/13 exact matches** with `tests/verify.py`.
2. **All 30 SLA Ceilings**: Independently parsed the 5×6 markdown table in `environment/CONTRACT.md` and confirmed **30/30 exact matches** with `CEILINGS` in `tests/verify.py`.
3. **3D Patch Coordinates, Carriers, Compounding & Thermal Conservation**:
   - `PATCH_OFFS = meshgrid([-4.5, -1.5, 1.5, 4.5], indexing="ij").reshape(64, 3)`, normalized `(center + PATCH_OFFS - 48.0) / 48.0` (`<= 2e-6`);
   - `ref_carriers`: modulus clamped to `[0, 1]`, phase `(2π / 1.5) * f_mhz * (VOXEL_DISP @ axis.T)` (`<= 3e-6 MPa`);
   - `pressure_voxels`: `|sum_s w_s K_{b,v,s} exp((f/0.4) A_s + 2π i f D_s)|` (`<= 5e-6 MPa`);
   - `thermal_step`: deposits `S = alpha * sum_{b,q} dwell[b,q] P[b,q]^2`, runs 3 simultaneous conservative finite-volume diffusion substeps (`max_cons_err = 2.27e-13 <= 1e-10`) with zero exterior face conductance, then applies single cooling `retain * U / C`.
4. **Closed-Loop Servo, Hydrophone, Optical Bridge, Scoring & Early Stop**:
   - Exact match on `R_e = G tanh((W vec(Theta_e)) / 0.55)`, `z_e` / `c_e` dynamics (`p(jump=0)=0.55`, bounds redraw with fixed `R_e`), partial transition `(1-t) z_{e-1} + t z_e` and `(1-t^2) c_{e-1} + t^2 c_e`, causal envelope lag `g_l = lag g_{l-1} + (1 - lag) p_l` with `g_{-1} = 0`, circular slip `np.roll(g[b], -h)[j] == g[b, (j+h) % N]`, affine ramp `u + (2j/(N-1)-1) r`, circularly adjacent impulse pair, optical wrapping `2π ((u/pitch + 0.5) mod 1 - 0.5)` with per-epoch `o ~ U[0, pitch)`, all 6 session metrics (`L_e`, `Commission`, `Tracking`, `Peak`, `Field`, `Half-max`, `Thermal`), early-stop trigger after 64 sessions, isolated `uid=65534` candidate worker (root verifier never imports candidate code), and byte-for-byte reverse-order fresh-worker replay across 2 sessions.

---

## 6. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Inspected native Harbor 0.28.0 receipts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (no redundant Harbor re-run executed):
- **Oracle** (`bme-168-miccai-tfusoperator-operator-learn-oracle/bme-168-miccai-tfusoperator-oper__LD8itsd`):
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info = null`, `verifier_result = {'rewards': {'reward': 1.0}}`, `task_checksum = 8a6189f5b1c927a68f368aa30d51c0e6a214f91df2607f97ce95c66981e058ca`
  - `verifier/results.json`: `42/42` cases passed across all 8 families over `304` sessions (`76` per regime × `4` interleaved regimes), `elapsed_sec = 53.50`, `max_rss_mib = 578.66`, `early_stopped = false`, `spawned_children = False`, exact byte-for-byte reverse replay.
- **NOP** (`bme-168-miccai-tfusoperator-operator-learn-nop/bme-168-miccai-tfusoperator-oper__XCSnegP`):
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info = null`, `verifier_result = {'rewards': {'reward': 0.0}}`, identical `task_checksum = 8a6189f5b1c927a68f368aa30d51c0e6a214f91df2607f97ce95c66981e058ca`
  - `verifier/results.json`: `3/4` passed (`1` failed cleanly on `NotImplementedError` in `DualEncoder.frames`), `elapsed_sec = 1.72`.
- **Post-Verification Immutability**: Latest file mtime in `tasks/bme-168-miccai-tfusoperator-operator-learn/` (`2026-12-30 13:21:51+08:00`) strictly precedes both Harbor runs (`13:22:13+08:00` and `13:23:29+08:00`).

---

## Final Decision
Approved as **`ready_for_luna`** with score **99/100** and **0 defects**.
