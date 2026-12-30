# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-168-miccai-tfusoperator-operator-learn`

**Verdict**: `ready_for_luna`  
**Audit Score**: `97 / 100`  
**Defects**: `0`  
**Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-168-miccai-tfusoperator-operator-learn`  
**Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-168-miccai-tfusoperator-operator-learn`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **Publication Year & Source**: `seed_spec.json` confirms `pub_year = 2026`, venue `MICCAI` (Workshop on Digital Twin for Healthcare at MICCAI 2026, arXiv:2608.01839v1, 3 Aug 2026), repo `https://github.com/cmme-lab/tfusoperator`.
- **Full-Text Artifacts on Disk**:
  - `paper.pdf`: valid PDF 1.7 document (`%PDF-`, 1.2 MiB, 10 pages, symlinked from prefetched archive).
  - `paper.txt`: 27,413 bytes (`>= 14,000` chars threshold), full text verified.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/figure/table mapping (§2.1 Eq 1, §2.2, §2.3 Eqs 2–7 & Fig 1, §3.1–3.2 Table 1 & Fig 2, §4–5) to exact upstream files and symbols (`dataset.py`, `models/{model,encoder,conditioning,latent_processor,decoder}.py`, `train.py`, `utils.py`).
- **Official Repository & Critical-Path Integration**:
  - `upstream-repo/` verified at exact `head_sha = a51acc7c6f0e2626703f02bf4137d1ce3daa30f2` (`git rev-parse HEAD`).
  - Direct diff comparison confirms all 5 core neural operator modules (`conditioning.py`, `decoder.py`, `encoder.py`, `latent_processor.py`, `model.py`) are extracted from `upstream-repo/models/` into `environment/models/` with only identifying docstrings/unused helpers stripped and three `# Extension point` hooks appended.
  - The frozen neural operator (`FieldModel` + `bank.f32`, 375,920 bytes) executes on the critical path for every sector and band (`48` forward passes per phantom across 288 hidden phantoms = 13,824 passes), guarded by SHA-256 prefix verification and an isolated trusted reference model check (`K <= 3e-6 MPa`). Role B's `C2: standalone-bypass` control fails (`reward = 0.0`, 14/93 checks pass).

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Case-insensitive regex scans confirm **ZERO** paper title (`tFUSOperator`), individual author names (`Minjee Seo`, `Haris Ghafoor`, `Minju Seol`, `Seonaeng Cho`, `Kyungho Yoon`), venue (`MICCAI`), DOI, arXiv/bioRxiv ID (`2608.01839`), or GitHub/GitLab URL leaks.
  - `environment/models/LICENSE` retains only the standard MIT copyright line (`Copyright (c) 2026 CMME Lab`) required for MIT license compliance, with no paper title, author names, venue, arXiv ID, or repository URL.
  - No task-root `README.md` exists.
- **Full Task Directory (`tasks/bme-168-miccai-tfusoperator-operator-learn/`)**:
  - Confirmed **ZERO** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`.

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Biomedical Engineering Computation**: End-to-end 3D transcranial focused ultrasound (tFUS) digital-twin bench workflow combining:
  1. 3D physical skull/focal ROI coordinate registration (`DualEncoder.frames`) for a real dual-encoder / DiT-conditioned latent processor / focal query decoder neural operator;
  2. Acoustic carrier phase synthesis (`Decoder.carriers`, `c0 = 1.5 mm/µs`, 250/400/500 kHz);
  3. Coupled multi-frequency magnitude-only hydrophone array calibration (`FieldModel.calibrate`) under multi-cycle delay wrapping, per-burst circular trigger slips (`h ∈ {0..6}`), linear electronic drift (`u + (j-3)r`), and circular adjacent impulsive corruptions (`(k, (k+1)%7)`);
  4. Coherent 3D transcranial pressure compounding (`Decoder.compound`) evaluated via delay/attenuation RMS, relative L2 field error, FWHM Dice loss, and peak pressure error.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, retains default root user, sets single-threaded CPU env vars, and runs 100% offline deterministically with zero external network fetches.
  - Measured Harbor oracle peak RSS: `538.16 MiB` (`<= 3072 MiB` budget), 0 VRAM, runtime `26.481 s` (`22.7×` margin under `600 s` timeout).

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **Non-Triviality & No Recipe Leak**: `CONTRACT.md` specifies geometry, coordinate normalization, carrier phase sign, acquisition noise/nuisance physics, tolerances, and scoring equations cleanly without leaking algorithmic recipes (no mention of spectral initialization, pairwise delay consensus, or 7×7 orthogonal projection-bank profiling). The problem is non-convex multi-frequency phaseless retrieval coupled with discrete burst slip + circular adjacent outlier identification.
- **Oracle Integrity (`solution/`)**: `solve.sh` only copies `inverse.py` and appends `encoder.inc`, `model.inc`, and `decoder.inc` below `# Extension point` in `models/{encoder,model,decoder}.py`. Zero inspection of `/tests/`, zero hardcoded answers or hidden seeds.
- **Independent Discrimination Controls Verified on Disk (`b-controls/out_*`)**:
  - `C1: nop` → `reward = 0.0` (`14/92` checks)
  - `C2: standalone-bypass` → `reward = 0.0` (`14/93` checks; Delay RMS `1.69225` vs `0.00221`)
  - `C3: pilot-only` → `reward = 0.0` (`25/93` checks; Delay RMS `0.03980`, Log-tx RMS `0.01958`)
  - `C4: strong-competent-baseline` (exact pipeline + spectral/unwrap/Huber-GN + burst slip search + Huber-IRLS linear baseline, without exact adjacent-pair exclusion) → `reward = 0.0` (`25/93` checks; Delay RMS `0.03770`, Log-tx RMS `0.01628`, fails all 12 regimes & all 5 pooled limits)
  - `C5: strong-exact-no-ramp` (exact pipeline + exact 7×7 `(h, k)` search + constant offset `u` projection, omitting linear ramp `r`) → `reward = 0.0` (`25/93` checks; Delay RMS `0.03964`, Log-tx RMS `0.02223`, fails all 12 regimes & all 5 pooled limits)
- **Oracle Headroom**: All 5 pooled metrics achieve `+21.69%` to `+29.71%` headroom (`>= 15%`), and all 60 per-regime metrics across 12 hidden regimes achieve `+19.3%` to `+52.6%` headroom. Zero flaky host-load timing checks.

## 5. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`) (PASS)
1. **Static Integrity Hashes**: Independently re-hashed all 9 `IMMUTABLE_SHA256` files and all 3 `EDITABLE_PREFIX` byte prefixes (ending exactly at `    # Extension point\n`) in `tasks/bme-168-miccai-tfusoperator-operator-learn/environment/` — 12/12 exact SHA-256 matches with `tests/verify.py`.
2. **3D Patch Coordinates (`ref_frames`)**: `CONTRACT.md` specifies 12³ voxels at `(i,j,k) - 5.5` mm, z-fastest C order, nonoverlapping 3³ patch mean centers normalized `0 mm → -1`, `96 mm → +1`. `verify.py` computes `PATCH_OFF = meshgrid([-4.5, -1.5, 1.5, 4.5], indexing="ij").reshape(64, 3)` and `(center + PATCH_OFF - 48.0) / 48.0` (`<= 2e-6`). Exact match.
3. **Carrier Phase & Compounding (`ref_carriers`, `ref_compound`)**: `verify.py` clamps raw pressure to `[0, 1]`, applies `exp(1j * 2π * (hz/1e6) * (DISP @ axis.T) / 1.5)` (`<= 3e-6 MPa`), and compounds `|sum_s w[s] K[b,v,s] exp((f/0.4) A[s] + 2π i f D[s])|` (`<= 5e-6 MPa`). Exact match.
4. **Burst Slip, Affine Drift, Circular Adjacent Impulses & Scoring (`generate_phantom`, `evaluate_outputs`)**: Recorded slot `j` maps to commanded `(j + h) % 7` (`h ∈ [0,6]`), baseline `u + (j-3)r` (`|u| <= 0.03, |r| <= 0.01`), exact adjacent pair `(k, (k+1)%7)` in `[0.045, 0.14]` MPa with no clipping, `d_true` zero-mean span `<= 6.68 <= 6.7 µs`, `a_true ∈ [-0.62, 0.38]`, `P ∈ [240,360]`, `B ∈ [48,80]`, `Q ∈ [2,10]`, `imp_p <= 0.12`. Regime ceilings scale by `mean(fs) / 0.0025`, pooled scores take the unscaled arithmetic mean across 12 regimes, and comparisons are inclusive (`<=`). Exact match.

## 6. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Inspected artifacts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (no redundant Harbor re-run needed):
- **Oracle** (`bme-168-miccai-tfusoperator-operator-learn-oracle/bme-168-miccai-tfusoperator-oper__e64HJCN`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `reward_valid = true`, `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `task_checksum = 18a1b0a65da374274481d190c649258bdd957ec9c3b4201e370bd66959d600ce`
  - `verifier/results.json`: `93/93` checks PASS across `static_integrity` (13), 12 hidden regimes (72 checks over 288 phantoms), `pooled_scoring` (5), `fresh_isolation` (2), and `resource_budget` (1); `runtime_sec = 26.481`, `peak_rss_mib = 538.16`.
- **NOP** (`bme-168-miccai-tfusoperator-operator-learn-nop/bme-168-miccai-tfusoperator-oper__DdDW2ew`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `reward_valid = true`, `verifier_result.rewards.reward = 0.0`, `exception_info = null`, identical `task_checksum = 18a1b0a65da374274481d190c649258bdd957ec9c3b4201e370bd66959d600ce`.
  - `verifier/results.json`: `14/92` checks PASS (`78` failed), `runtime_sec = 8.653`.
- **Post-Verification Immutability**: Latest file modification in `tasks/bme-168-miccai-tfusoperator-operator-learn/` (`2026-12-30 10:37:16+08:00`) strictly precedes both Harbor runs (`10:46:55+08:00` and `10:47:45+08:00`).

---

## Final Decision
Approved as **`ready_for_luna`** with score **97/100** and **0 defects**.
