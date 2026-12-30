# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1) — `bme-168-miccai-tfusoperator-operator-learn`

**Verdict**: `ready_for_luna`  
**Audit Score**: `98 / 100`  
**Defects**: `0`  
**Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-168-miccai-tfusoperator-operator-learn`  
**Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-168-miccai-tfusoperator-operator-learn`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **Publication Year & Source**: `seed_spec.json` confirms `pub_year = 2026`, venue `MICCAI` (Workshop on Digital Twin for Healthcare at MICCAI 2026, arXiv:2608.01839v1, 3 Aug 2026), official repo `https://github.com/cmme-lab/tfusoperator`.
- **Full-Text Artifacts on Disk**:
  - `paper.pdf`: valid 10-page PDF verified by `pdfinfo` (`Title: tFUSOperator: Operator Learning for Transcranial Focused Ultrasound Digital Twins`, symlinked from prefetched archive).
  - `paper.txt`: `27,413` bytes (`>= 14,000` chars requirement), full text verified.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping of paper sections/equations/figures/tables (§2.1 Eq 1, §2.2, §2.3 Eqs 2–7 & Fig 1, §3.1–3.2 Table 1 & Fig 2, §4–5) to exact upstream repo paths and symbols (`dataset.py`, `models/{model,encoder,conditioning,latent_processor,decoder}.py`, `train.py`, `utils.py`).
- **Official Repository & Critical-Path Integration**:
  - `upstream-repo/` verified at exact `head_sha = a51acc7c6f0e2626703f02bf4137d1ce3daa30f2` (`git rev-parse HEAD`).
  - Line-level overlap between `upstream-repo/models/` and `environment/models/`: `conditioning.py` (`100.0%`, 174/174 lines), `latent_processor.py` (`100.0%`, 107/107 lines), `encoder.py` (`98.5%`, 269/273 lines), `decoder.py` (`95.0%`, 133/140 lines), `model.py` (`93.2%`, 110/118 lines) — retaining the genuine upstream neural operator architecture with identifying docstrings stripped and `# Extension point` hooks appended.
  - Frozen `FieldModel` + `bank.f32` (`375,920` bytes, 93,980 float32 weights) runs on the critical execution path for all 432 hidden sessions, enforced via exact SHA-256 integrity checks and isolated trusted reference `K` validation (`<= 3e-6 MPa`). Role B's `C2 (standalone-bypass)` fails immediately on session 0 (`reward = 0.0`, `18/72`).

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Case-insensitive regex scan confirms **ZERO** paper title (`tFUSOperator`), author names (`Minjee Seo`, `Haris Ghafoor`, `Minju Seol`, `Seonaeng Cho`, `Kyungho Yoon`), venue (`MICCAI`), DOI, arXiv/bioRxiv ID (`2608.01839`), or GitHub/GitLab URL leaks.
  - `environment/models/LICENSE` retains only the standard MIT copyright notice (`Copyright (c) 2026 CMME Lab`) required for license compliance, with zero paper title, author names, venue, arXiv ID, or repo URL.
  - No task-root `README.md` exists.
- **Full Task Directory (`tasks/bme-168-miccai-tfusoperator-operator-learn/`)**:
  - Confirmed **ZERO** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), including binary `strings` scan on `environment/bank.f32`.
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Biomedical Engineering Computation**: End-to-end 3D transcranial focused ultrasound (tFUS) phased-array neural-operator online calibration & causal exposure tracking workflow:
  1. 3D skull/focal ROI coordinate registration (`DualEncoder.frames`) feeding the frozen dual-encoder / DiT-conditioned latent processor / focal-query decoder neural operator;
  2. Multi-band (250/400/500 kHz) acoustic carrier synthesis (`Decoder.carriers`, `c_0 = 1.5 mm/µs`);
  3. Magnitude-only multi-frequency hydrophone commissioning (`epoch = 0`) under multi-cycle phase wrapping, circular 7-slot burst trigger slips, affine drift, and circularly adjacent impulse pairs;
  4. Causal online viscoelastic coupling-pad state-space tracking (`z_e, c_e`, coupling matrix `H`, 9-hypothesis discrete `shocks`) from lagging (`lag`), circularly slipped, baseline-drifted, impulse-corrupted monitor envelope scans across epochs `1..8`;
  5. Coherent 3D transcranial pressure synthesis (`Decoder.compound`) and causal cumulative squared-pressure acoustic exposure mapping.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded env vars (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and executes 100% offline deterministically.
  - Harbor oracle peak RSS is `580.71 MiB` (`<= 3072 MiB` budget), 0 VRAM, 0 child processes, and runtime `78.455 s` (`6.88x` margin inside the `540 s` processing deadline / `7.65x` inside `600 s` timeout).

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **Non-Triviality & Zero Recipe Leak**: `CONTRACT.md` defines geometry, interfaces, noise/nuisance physics, viscoelastic dynamics, causal streaming protocol, metrics, and all 42 ceilings unambiguously without leaking algorithmic recipes (no mention of spectral initialization, pairwise delay consensus, rank-2 residual-maker projection banks, or branch-pruned joint MAP/Kalman updates).
- **Oracle Integrity (`solution/`)**: `solve.sh` only copies `inverse.py` and appends `encoder.inc`, `model.inc`, and `decoder.inc` below `    # Extension point` in `models/{encoder,model,decoder}.py`. Zero inspection of `/tests/`, zero hardcoded answers or hidden seeds.
- **Independent Discrimination Controls Verified on Disk (`b-controls/r1_controls/`)**:
  - `C1 (nop)`: `reward = 0.0` (`18/72` cases passed)
  - `C2 (standalone-bypass)`: `reward = 0.0` (`18/72` cases passed; caught immediately on session 0 by `invariants.carriers_max_err`)
  - `C3 (r0_static — archived Round-0 winning strategy)`: bug-free full commissioning (`Commission = 0.00620`, passes all 6 regimes!) + static `X_e = X_0` → `reward = 0.0` (`36/72`; fails all 6 regimes and 5/6 pooled metrics: `Delay=0.18632`, `Trans=0.14798`, `Field=0.26623`, `Half-max=0.29276`, `Exposure=0.08327`)
  - `C4 (strong_gaussian — strong competent baseline)`: bug-free full commissioning (`Commission = 0.00620`) + exact `c_e`, `lag`, `fraction`, circular slip, affine baseline, and 2-adjacent-impulse trimming with continuous Gaussian MAP (omitting discrete 9-hypothesis `shocks`) → `reward = 0.0` (`39/72`; fails all 6 regimes and 5/6 pooled metrics: `Delay=0.03161`, `Trans=0.02593`, `Field=0.04728`, `Half-max=0.04980`, `Exposure=0.00943`)
  - `C5 (strong_nomem — strong shock-aware decoupled baseline)`: bug-free full commissioning (`Commission = 0.00620`) + exact 9-hypothesis `shocks` + exact slip/baseline/2-imp, omitting slow viscoelastic memory `c_e` and transitional `fraction[l]` → `reward = 0.0` (`36/72`; fails all 6 regimes and 5/6 pooled metrics: `Delay=0.10093`, `Trans=0.09897`, `Field=0.15493`, `Half-max=0.16586`, `Exposure=0.03846`)
- **Oracle Headroom**: Independently verified across all 42 ceilings from `oracle/verifier/results.json`: minimum headroom is **`+18.27%`** (`regime_oblique.delay`: `0.011115 <= 0.01360`), maximum is **`+51.89%`** (`regime_dropout.exposure`: `0.004306 <= 0.00895`), with **0 metrics below 15%**. Worst-case volume peak relative error is `0.05673 <= 0.12` across all `46,656` volumes.

## 5. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`) (PASS)
1. **Immutable & Extension-Prefix Hashes**: Independently re-hashed all 10 `IMMUTABLE_SHA256` files and all 3 `EXTENSION_PREFIX` prefixes (ending with exact `    # Extension point\n`) in `tasks/bme-168-miccai-tfusoperator-operator-learn/environment/` — `13/13` exact SHA-256 matches with `tests/verify.py`.
2. **All 42 Ceilings**: Independently parsed the 7×6 threshold table from `environment/CONTRACT.md` and verified exact 42/42 equality against `CEILINGS` in `tests/verify.py`.
3. **3D Patch Coords & Acoustic Carrier/Compounding (`ref_frames`, `ref_carriers`, `ref_compound`)**: `PATCH_OFF = meshgrid([-4.5, -1.5, 1.5, 4.5], indexing="ij").reshape(64, 3)`, normalized `(center + PATCH_OFF) / 48.0 - 1.0` (`<= 2e-6`); carrier modulus clamped to `[0, 1]` and phase `(2π / 1.5) * f_mhz * (DISP @ axis.T)` (`<= 3e-6 MPa`); compounding `|sum_s w_s K_{b,v,s} exp((f/0.4) A_s + 2π i f D_s)|` (`<= 5e-6 MPa`). Exact match with `CONTRACT.md`.
4. **Viscoelastic Dynamics, Lagging Monitor Scan & Causal Exposure (`generate_session`, `main`)**: Exact match to `CONTRACT.md` on `z_e = rho z_{e-1} + jump + noise`, `c_e = beta c_{e-1} + (1 - beta) z_e`, zero-mean delay rows in `H`, `0.55` zero-jump probability, bounds redraw rule, `g_{-1} = 0`, `g_l = lag g_{l-1} + (1 - lag) p(..., Y_l)`, circular slip `(j + h) % N`, affine baseline `u + (2j/(N-1) - 1) r` with `|u| <= 0.024, |r| <= 0.019`, adjacent impulse pair in `[0.045, 0.14]` MPa, causal streaming via isolated `uid=65534` worker, cumulative exposure `E_e`, and byte-for-byte reverse-order fresh-worker replay across 2 distinct regimes (`Oblique`, `Memory`).

## 6. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Inspected actual Harbor 0.28.0 artifacts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (no redundant Harbor re-run performed):
- **Oracle** (`bme-168-miccai-tfusoperator-operator-learn-oracle/bme-168-miccai-tfusoperator-oper__96njadH`):
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info = null`, `verifier_result = {'rewards': {'reward': 1.0}}`, `task_checksum = c1eed91426c45a893d4026f688896d6e577575c0d2b3346553bd0b02da54d079`
  - `verifier/results.json`: `72/72` cases passed (`workspace_integrity` 15/15, `interface_and_physics_invariants` 10/10, 6 regimes × 6 = 36/36 over 432 sessions, `pooled_and_runtime_replay` 11/11); `elapsed_sec = 78.455`, `peak_rss_mib = 580.71`, `max_children = 0`, `max_peak_rel_err = 0.05673`.
- **NOP** (`bme-168-miccai-tfusoperator-operator-learn-nop/bme-168-miccai-tfusoperator-oper__8uCFheN`):
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info = null`, `verifier_result = {'rewards': {'reward': 0.0}}`, identical `task_checksum = c1eed91426c45a893d4026f688896d6e577575c0d2b3346553bd0b02da54d079`.
  - `verifier/results.json`: `18/72` cases passed (`54` failed cleanly on `NotImplementedError`), `elapsed_sec = 2.334`, `peak_rss_mib = 529.77`.
- **Post-Verification Immutability**: Latest file modification in `tasks/bme-168-miccai-tfusoperator-operator-learn/` (`2026-12-30 11:36:12+08:00`) strictly precedes both Harbor runs (`11:36:24+08:00` and `11:36:57+08:00`).

---

## Final Decision
Approved as **`ready_for_luna`** with score **98/100** and **0 defects**.
