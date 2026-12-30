# Role C Independent Engineering, Real-Systems & Anonymity Audit Report — `bme-157-jamia-real-world-federated-learnin`

- **Audit Verdict**: **`ready_for_luna`**
- **Overall Score**: **`98 / 100`**
- **Real Defects Found**: **`0`**
- **Subdomain / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only)
- **Audit Scope**: Post-Role B verifier repair audit (verifying full resolution of Blockers 1 & 2 from `C-FINAL-REPORT.md` plus complete end-to-end engineering, real-systems, anonymity, fairness, and Harbor 0.28.0 receipt verification)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Grounding

| Requirement | Verification Result | Evidence |
|---|---|---|
| Publication Year `in (2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2025` (JAMIA, DOI `10.1093/jamia/ocae259`) |
| Full-Text `paper.txt` (`>= 14,000` chars) | **PASS** | `63,105` bytes (`paper.txt` verified readable on disk) |
| Valid `paper.pdf` | **PASS** | `PDF document, version 1.7, 27 page(s)` (`2.1M`) |
| `PROVENANCE.md` Paper ↔ Repo Mapping | **PASS** | Maps Materials & Methods Fig. 1, Table 1, Table 2 (Phases 4–5), Eq. 1–2, and Tables A.1–A.7 directly to 5 upstream Kaapana files and documents 7 real upstream defects |
| `upstream-repo/` Exact `head_sha` | **PASS** | `git rev-parse HEAD` = `0e968a059c4d4087ba6557bc528ee18b843acd4d` (exact match to `seed_spec.json`); all 5 mapped upstream files verified present on disk (`KaapanaFederatedTraining.py` 31K, `run_nnunet_federated.py` 21K, `seg-check/files/start.py` 43K, `ensemble.py` 14K, `dice-evaluation/files/start.py` 23K) |
| Substantive Critical-Path Integration | **PASS** | Vendored `KaapanaFederatedTrainingBase`, `nnUNetFederatedTraining`, `seg_check`, `ensemble`, and `dice_evaluation` execute directly on the critical path; `standalone_bypass` caught mechanically (`0.0`, `8/28`) via injected `LocalFederationBackend` audit and direct exported `checkpoint_final.pth` inference |

---

## 2. Day-1 Anonymity & Zero Provenance / Infrastructure Leak Check

Automated regex, URL, and binary metadata scans were run across `tasks/bme-157-jamia-real-world-federated-learnin/`:

- **Agent-Visible Provenance Scan** (`instruction.md`, `task.toml`, `environment/**`):
  - **0 leaks** of paper title, author names, venue (`JAMIA`), DOI (`10.1093/jamia/ocae259`), arXiv ID (`2405.09409`), hospital/institution names (`DKFZ`, `Charité`, `UKM`, `UKK`, `UKSH`, `UKF`, `TUM`, `LMU`), or any `http://`/`https://`/GitHub/GitLab URLs.
  - All `38` `.nii.gz` smoke fixtures verified clean (`gzip` `FNAME` flag `flg & 0x08 == 0`, `mtime == 0`).
  - **0** `__pycache__` directories or `.pyc` files across the entire task tree (`tests/test.sh` exports `PYTHONDONTWRITEBYTECODE=1`).
- **Full Task-Tree Infrastructure Leak Scan** (`tasks/bme-157-jamia-real-world-federated-learnin/**`):
  - **0 leaks** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 720.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Gate

- **Container Configuration (`environment/Dockerfile`)**:
  - Authorized base image `bmebench-base-neuro-signal:arm64`, default `root` user, CPU-only (`0` VRAM), deterministic thread pins (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`), strictly offline.
- **Authentic Biomedical Engineering Computation**:
  - Executes realistic 3D thoracic CT NIfTI-1 volumetric segmentation (`Cons`, `GGO`, rare `PE`) across heterogeneous physical voxel spacings (`1.05–2.30 mm`, `(25.5, 30.0, 30.0) mm` FOV), HU scanner offsets/gains/beam-hardening ramps, low-dose quantum noise, annotation heterogeneity/corruption, and ingestion hazards.
  - Runs genuine multi-round federated orchestration (`-2, -1, 0..T`) via `nnUNetFederatedTraining` / `KaapanaFederatedTrainingBase` over `AuthenticatedTarCipher`-encrypted `.tar` transfers, privacy-audited Round `-2` dataset fingerprinting (`<= 8192 B`, zero raw voxel key `"v"`), `recovery_conf.json` crash resumption, `fed_dc` daisy-chaining derangement, `FedRad3DSegNet` 3D volumetric segmentation, and independent MONAI physical-spacing clinical evaluation (`DSC`, `NSD @ 1mm`, `HSD [mm]`, `NAVE`, Eq. 2 multi-site ranking).
- **Resource & Runtime Budget**:
  - Peak RAM in fresh Harbor `oracle` verification: **`1.1929 GiB`** (`<= 3.0 GiB` limit, `60.2%` headroom).
  - Verifier elapsed time: **`285.81s`** under heavy host load (`148.27s` unloaded) vs `720.0s` timeout (`2.52×–4.86×` headroom).
- **Oracle Integrity (`solution/solve.sh`)**:
  - Confirmed zero references to `/tests`, verifier scripts, `/logs/verifier`, or network calls; writes strictly to the 7 solver-editable modules under `/workspace/fedrad/` and leaves read-only `local_backend.py` untouched (`SHA-256 = 2d389c4e3a41a644d2d931c922a58090fb57ff6b8685a67f89274d6d3832fc6f`).

---

## 4. Verification of Role B Post-Gate Repairs & Ground-Truth Spot-Checks

Confirmed both blockers raised in `C-FINAL-REPORT.md` are fully resolved in `tests/verify_all.py` and `tests/test.sh`:

1. **Blocker 1 Resolved — NumPy 2.x `np.bool_` / Scalar JSON Serialization (`tests/verify_all.py` L69–L118, L320–L373, L1102)**:
   - Added recursive `_to_jsonable(...)` (converting `np.bool_`, `np.integer`, `np.floating`, `np.ndarray`, `Path`, including NumPy scalar dict keys) and `_json_default(...)` fallback to `CaseRecorder.add(...)` and `json.dump(...)`.
   - Wrapped all candidate scalar comparisons in `unit_dice_evaluation_and_ranking` with `float(...)` and all boolean flags with Python `bool(...)`. Also accepts `(list, tuple, np.ndarray)` for `target_spacing` in `_check_fingerprint_accuracy`.
2. **Blocker 2 Resolved — Undocumented `"skip"` Substring Trap Removed (`tests/verify_all.py` L375–L417)**:
   - Removed `d_skip` (`m_skip_me`) and the undocumented `"skip"` path-exclusion assertion from `unit_ensemble_model_combinations`.
   - Retains strict `CONTRACT.md` §4.3 requirements: grouping by matching `seg_info.json` (`d_bad` incompatible schema excluded), enumerating `C(3,2) + C(3,3) = 4` combinations, and verifying exact subset probability averaging (`max_diff <= 1e-4`; starter `nop` fails with `0.208333`).
3. **Additional Contract Spot-Checks (`tests/verify_all.py` vs `environment/CONTRACT.md`)**:
   - `unit_dice_evaluation_and_ranking` (L307–L373 vs §4.4): Anisotropic spacing `(2.5, 1.0, 0.8)` mm produces physical `HSD = 2.5 mm` (vs voxel-space `1.0`), exact FN penalties `(0.0, 0.0, 260.0, 20.0)`, empty-GT omission (`3 not in cand_ev`), and tie-aware average ranks (`M_A=1.4375`, `M_B=2.375`, `M_C=2.1875`). **100% mathematically exact and fair.**
   - `unit_fed_dc_derangement_and_fed_avg_safety` (L419–L536 vs §4.2): Verifies strict derangement across 2/3/4 sites, `agg_rate` precedence over `dc_rate`, no in-place mutation in `fed_avg`, and active-subset averaging without client 0 (`(10.5, 19.5)` convex-hull bound). **100% fair and non-overconstrained.**
   - `unit_seg_check_harmonization_quarantine` (L199–L305 vs §4.1) & `unit_round_minus2_fingerprint_accuracy_and_privacy` (L538–L627 vs §4.2): Every assertion, metric formula, privacy bound (`<= 8192 B`, no `"v"`), and all 17 `THRESHOLDS` entries match `CONTRACT.md` §4–§5 verbatim.

---

## 5. Anti-Shortcut, Fairness & Discrimination Gate

- **No Recipe Leakage & Fair Headroom**: `CONTRACT.md` specifies exact interfaces, physics conventions, privacy invariants, and dual-lock thresholds without leaking closed-form algorithms. Every continuous threshold preserves **`>= 15.0%`** oracle headroom (`15.0%` on S1 NSD error up to `123.7%` on worst-regime PE DSC) with bit-exact repeat-run determinism (`0/61` mask mismatches).
- **Competent Baseline Discrimination (from `B-REPORT.md`)**:
  - Harbor `nop`: **`0.0`** (`3/28` passed)
  - `standalone_bypass`: **`0.0`** (`8/28` passed; caught by independent backend anti-bypass & encryption/round audit)
  - `decoupled_static_naive`: **`0.0`** (`8/28` passed)
  - `strong_trimmed_baseline` (bug-free 16-ch anatomical features, CE+Dice, staleness + trimmed mean, CC cleanup, sample-count Spec): **`0.0`** (`11/28` passed; fails 12/14 regimes & all 5 clinical axes)
  - `ultra_strong_cosine_baseline` (21-ch features, canonical gauge, physical-volume CC, cosine-weighted robust FL, scalar Spec): **`0.0`** (`20/28` passed; fails 4 regimes `R05/R07/R08/R14` across 3 families + 4 pooled axes `Axis 1/2/3/4`)

---

## 6. Fresh Native Harbor 0.28.0 Receipt Verification

Verified actual post-repair Harbor 0.28.0 receipts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (no redundant `harbor run` invoked). Confirmed latest task file mtime (`2026-12-30T01:57:06Z` on `tests/test.sh` and `tests/verify_all.py`) strictly precedes both Harbor runs, and both share the exact same `task_checksum` (`77a1754a176360c9d533bdc48676484f9ff0822ed541ced6b8b5deb8e4a66d02`):

- **Harbor `oracle`** (`bme-157-jamia-real-world-federated-learnin-oracle/bme-157-jamia-real-world-federat__FuE5UZX`):
  - `started_at`: `2026-12-30T01:57:27Z`, `finished_at`: `2026-12-30T02:02:31Z`
  - `verifier/reward.txt` = **`1.0`**, `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: **`28 / 28` passed** across all 8 families (`F1`–`F8`), `elapsed_sec: 285.81`, `peak_ram_gib: 1.1929`, `0/61` determinism mismatches
- **Harbor `nop`** (`bme-157-jamia-real-world-federated-learnin-nop/bme-157-jamia-real-world-federat__JDCDQz7`):
  - `started_at`: `2026-12-30T02:02:37Z`, `finished_at`: `2026-12-30T02:05:04Z`
  - `verifier/reward.txt` = **`0.0`**, `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: **`3 / 28` passed** (`25 / 28` failed), `elapsed_sec: 129.69`

---

## 7. Score Breakdown

| Category | Score | Notes |
|---|---:|---|
| Paper & Official Repo Grounding | 20 / 20 | Full-text 2025 JAMIA paper (`63,105 B`, 27p PDF) + exact Kaapana SHA + 5 critical-path vendored modules |
| Anonymity & Hygiene | 20 / 20 | Zero provenance/local/mirror/URL leaks; clean `.nii.gz` headers, `task.toml`, and `PYTHONDONTWRITEBYTECODE=1` |
| Real-BME-Systems Authenticity | 20 / 20 | Genuine 3D CT NIfTI + encrypted FL orchestration + crash recovery + MONAI physical-spacing evaluation (`1.19 GiB` peak RAM) |
| Fairness, Discrimination & Headroom | 19 / 20 | 100% contract-aligned (both prior verifier defects cleanly fixed), `>= 15%` headroom, defeats 5 strong controls |
| Harbor 0.28.0 Receipts & Verifier Quality | 19 / 20 | Fresh post-repair Harbor `oracle=1.0` (`28/28`) & `nop=0.0` (`3/28`) receipts matching exact task checksum with zero exceptions |
| **Total** | **98 / 100** | **Approved: `ready_for_luna`** |
