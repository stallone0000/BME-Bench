# Role B Blind Independent Verifier Report — `bme-157-jamia-real-world-federated-learnin`

## 1. Pre-Check: Anonymity, Hygiene & Real-BME-Systems Authenticity

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited all 31 text files across `instruction.md`, `task.toml`, and `environment/**` (zero paper titles, author names, venues, DOIs, arXiv IDs, hospital names, GitHub URLs, local usernames, hostnames, internal `/data/shared` paths, or mirror URLs). Verified all `.nii.gz` smoke fixtures have zero `FNAME` flag (`flg & 0x08 == 0`) and `mtime = 0`, and zero `__pycache__` directories exist.
- **Container & Infrastructure Integrity**: Confirmed `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` with default root user, and `environment/fedrad/runtime/local_backend.py` matches `PUBLIC-HANDOFF.md` SHA-256 `2d389c4e3a41a644d2d931c922a58090fb57ff6b8685a67f89274d6d3832fc6f`.
- **Real-BME-Systems Authenticity**: Verified full end-to-end execution through the vendored Kaapana/nnU-Net federated 3D radiology platform (`KaapanaFederatedTrainingBase`, `nnUNetFederatedTraining`, `seg_check`, `ensemble`, `dice_evaluation`, `ct_features`, `seg_model`, `experiment_runner`, and read-only `local_backend.py`) operating on physical-spacing 3D NIfTI-1 CT volumes, encrypted `.tar` round transfers, `recovery_conf.json` resumption, and MONAI 3D physical-spacing clinical metrics.
- **Contract Consistency**: `CONTRACT.md` specifies clear, unambiguous module contracts, physical conventions, privacy invariants, and dual-lock quantitative thresholds across all 6 axes.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-157-jamia-real-world-federated-learnin/tests/`)

Designed strictly from `CONTRACT.md` (without reading `solution/` prior to writing and executing the verifier):
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, strictly offline, crash-safe JSON/reward emission).
- `tests/hidden_generator.py`: Deterministic, physically grounded 3D thoracic CT phantom & 14-regime multi-institutional cohort generator operating in physical millimeters (`(25.5, 30.0, 30.0) mm` FOV, heterogeneous spacings `1.05–2.30 mm`, anatomical torso/ribcage/spine/mediastinum/lungs/vessels + `Cons`, `GGO`, `PE` lesions, scanner HU offset/gain/beam-hardening ramp/quantum noise, clinical annotation corruptions, raw ingestion hazards, and fault schedules).
- `tests/independent_metrics.py`: Independent 3D MONAI metric evaluator reading predicted `.nii.gz` masks directly from disk (never trusting candidate-reported metrics) to recompute `DSC`, `NSD @ 1mm` (physical mm), `HSD [mm]` (physical mm), `NAVE`, empty-GT disregard, exact FN penalties `(0.0, 0.0, 260.0, 20.0)`, multi-site average ranks, and exact centralized pooled Round `-2` foreground voxel statistics.
- `tests/verify_all.py`: Orchestrates **8 hidden verification families (28 total hidden test cases)** covering all 6 Contract Axes, determinism, and memory budget (`<= 3.0 GiB`).

### Hidden Test Families (8 Families, 28 Mandatory Cases)

| Family | Cases | Coverage |
|---|---:|---|
| `F1_integrity_antibypass` | 4 | `local_backend.py` SHA-256 integrity; independent backend injection verifying rounds `-2, -1, 0..T`, 100% encrypted `.tar` transfers, 0 privacy violations, and direct inference check on exported FL `checkpoint_final.pth`; bit-exact repeat-run determinism (`61/61` masks); peak RAM `<= 3.0 GiB` |
| `F2_unit_contracts` | 5 | `seg_check` atomic cyclic remapping, nuisance stripping, multi-file merge & 11 bad-case quarantines; `dice_evaluation` anisotropic physical spacing `HSD=2.5mm`, empty-GT omission, FN penalties `(0, 0, 260, 20)`, & tie-aware `compute_multi_site_ranking`; `ensemble_model_combinations` strict subset averaging; `fed_dc` strict derangement (2/3/4 sites) + agg precedence + `fed_avg` no-mutation & client-subset safety; standalone Round `-2` pooled fingerprint exactness & privacy (`<= 8192 B`, no `"v"`) |
| `F3_scanner_physics_anisotropy` | 5 | `R01_scanner_shift_skew` (HU offset/gain/ramp + class skew), `R02_anisotropic_spacing` (`1.05–2.30 mm`), `R03_low_dose_quantum_noise` (`σ=52–60 HU`) + Pooled Axis 2 (`S1 HSD`, `NAVE`) & Axis 3 (`S2 DSC`, `HSD`) |
| `F4_annotation_heterogeneity_corruption` | 3 | `R04_fragmented_auto_annotations` (50% fragmented auto sites), `R05_class_asymmetric_rare_pe` (swapped/fragmented Cons/GGO site holding 83% of clean rare PE), `R06_severe_label_swap_overseg` (Cons↔GGO swap + boundary over-segmentation) |
| `F5_missing_and_rare_pe` | 3 | `R07_silent_missing_pe` (two high-N sites silently leaving PE unlabeled), `R08_extreme_rare_pe_isolation` (only 1 of 4 sites carries PE) + Pooled Axis 5 (`S1 PE DSC`) |
| `F6_sample_disparity_specialization` | 4 | `R09_scarce_noisy_vs_strong_local` (`N=3` noisy vs `N=8` clean local phenotypes), `R10_heldout_shift_and_scarce_local` (`SITE_H` shift + scarce 0-PE local split) + Pooled Axis 1 (`S1 DSC`, `NSD`, `Spec_FL` rank) & Axis 4 (`S3 DSC`, `HSD`) |
| `F7_ingestion_hazards_and_dropouts` | 2 | `R11_ingestion_hazards_and_dropouts` (cyclic IDs, nuisance labels, multi-file splits, 10 quarantined hazards, offline dropouts, 1–2 round stragglers), `R12_heavy_straggler_and_multi_dropout` (5 sites, round-0 dropout rejoin, 2 simultaneous dropouts, lag-2 stragglers) |
| `F8_crash_recovery_feddc_compound` | 2 | `R13_crash_recovery_and_feddc` (`feddc` daisy-chaining + fatal site crash at round 2 forcing `recovery_conf.json` resumption), `R14_compound_real_world_stress` (5 sites combining scanner shift, low-dose noise, fragmented auto, silent missing PE, rare PE, dropouts, straggler, and mid-run crash recovery) |

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls + Native Harbor Baselines)

All wrong controls were executed in isolated `--rm --cpus=2` Docker containers (private scripts kept under `authoring/.../b-controls/`); Harbor `oracle` and `nop` were executed via native `harbor run -e docker`.

| Candidate | Reward | Cases Passed | Verify Time | S1 DSC | S1 NSD | S1 Rank | S1 HSD [mm] | S1 NAVE | S2 DSC | S2 HSD [mm] | S3 DSC | S1 PE DSC | Key Failure Modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Harbor `oracle`** | **`1.0`** | **28/28** | **148.27s** | **0.7405** | **0.6431** | **1.9634** | **5.266** | **0.3716** | **0.7665** | **4.710** | **0.7690** | **0.7164** | None (0 exceptions, peak RAM `1.18 GiB`) |
| **Harbor `nop`** (Control 1) | **`0.0`** | 3/28 | 110.61s | 0.0000 | 0.0000 | 3.3200 | 260.00 | 20.00 | 0.1020 | 188.31 | 0.0000 | 0.0000 | Fails all 5 unit tests, all 14 regimes, all 5 clinical axes, backend audit |
| `standalone_bypass` (Control 2) | **`0.0`** | 8/28 | 118.60s | 0.3220 | 0.2570 | 2.7100 | 67.28 | 5.29 | 0.3240 | 72.22 | 0.3600 | 0.1140 | Caught by `F1` independent backend anti-bypass (`enc=False`, `rounds_ok=False`), fails all 14 regimes & Axes 1–5 |
| `decoupled_static_naive` (Control 3) | **`0.0`** | 8/28 | 163.43s | 0.0000 | 0.0000 | 3.2900 | 260.00 | 20.00 | 0.0680 | 203.76 | 0.0000 | 0.0000 | Passes all 5 unit tests, collapses on clinical regimes & Axes 1–5 under voxel features + plain FedAvg |
| `strong_trimmed_baseline` (Control 4) | **`0.0`** | 11/28 | 150.68s | 0.5055 | 0.4316 | 2.0172 | 45.756 | 3.7161 | 0.5299 | 54.794 | 0.5420 | 0.0669 | Bug-free full classical solution (16-ch anatomical features, CE+Dice, staleness + coordinate-wise trimmed mean, CC cleanup, sample-count Spec): passes units + `R02`/`R04`, fails 12/14 regimes & all 5 clinical axes |
| `ultra_strong_cosine_baseline` (Control 5) | **`0.0`** | 20/28 | 152.04s | 0.7240 | 0.6334 | 2.2134 | 15.535 | 1.1457 | 0.7361 | 18.349 | 0.7564 | 0.5931 | Oracle's own 21-ch features + canonical gauge + physical-volume CC + cosine-weighted robust FL + scalar Spec: fails 4 regimes (`R05`, `R07`, `R08`, `R14`) and 4 pooled axes (`Axis 1` rank, `Axis 2` HSD/NAVE, `Axis 3` HSD, `Axis 4` HSD) |

---

## 4. Oracle Headroom, Determinism & Resource Verification

| Metric / Axis | Contract Threshold | Harbor `oracle` | Oracle Headroom | Status |
|---|---|---:|---:|---|
| A1a: S1 Pooled `DSC` *(error `1 - DSC`)* | `>= 0.690` (`<= 0.310`) | `0.7405` (`0.2595`) | **`16.3%`** | PASS |
| A1b: S1 Pooled `NSD @ 1mm` *(error `1 - NSD`)* | `>= 0.580` (`<= 0.420`) | `0.6431` (`0.3569`) | **`15.0%`** | PASS |
| A1c: S1 Mean Rank `r` (`Spec_FL`, optimal `1.0`) | `<= 2.15` (`r - 1 <= 1.15`) | `1.9634` (`0.9634`) | **`16.2%`** | PASS |
| A2a: S1 Pooled `HSD` [mm] | `<= 7.20` | `5.2660` | **`26.9%`** | PASS |
| A2b: S1 Pooled `NAVE` | `<= 0.44` | `0.3716` | **`15.5%`** | PASS |
| A3a: S2 Pooled `DSC` *(error `1 - DSC`)* | `>= 0.675` (`<= 0.325`) | `0.7665` (`0.2335`) | **`28.2%`** | PASS |
| A3b: S2 Pooled `HSD` [mm] | `<= 8.80` | `4.7103` | **`46.5%`** | PASS |
| A4a: S3 Pooled `DSC` *(error `1 - DSC`)* | `>= 0.675` (`<= 0.325`) | `0.7690` (`0.2310`) | **`28.9%`** | PASS |
| A4b: S3 Pooled `HSD` [mm] | `<= 8.80` | `4.6680` | **`47.0%`** | PASS |
| A5a: S1 Pooled Rare `PE DSC` *(raw rel)* | `>= 0.550` | `0.7164` | **`30.3%`** | PASS |
| A5b: Worst-Regime `S1 DSC` (`R08`, error) | `>= 0.560` (`<= 0.440`) | `0.6656` (`0.3344`) | **`24.0%`** | PASS |
| A5c: Worst-Regime `S1 HSD` (`R09`) [mm] | `<= 16.50` | `6.7649` | **`59.0%`** | PASS |
| A5d: Worst-Regime `S1 NAVE` (`R07`) | `<= 1.15` | `0.5826` | **`49.3%`** | PASS |
| A5e: Worst-Regime `S1 PE DSC` (`R05`, raw rel) | `>= 0.120` | `0.2684` | **`123.7%`** | PASS |
| A6: Round `-2` Fingerprint Max Rel Errors `(mean, sd, q)` | `<= (0.002, 0.005, 0.015)` | `(0.0000, 0.0000, 0.0040)` | **`73.0%`** | PASS |
| Determinism (`R01` repeat run) | `0` mask mismatches | `0 / 61` mismatches | Exact | PASS |
| Peak RAM Budget | `<= 3.00 GiB` | `1.1822 GiB` | **`60.6%`** | PASS |
| Verifier Timeout Headroom (`720.0s`) | `>= 4.0×` oracle verify | `148.27s` (`4.86×`) | **`4.86×`** | PASS |

- Temporary verification Docker image `bmebench-b-bme-157-jamia-real-world-federated-learnin:verify` was removed cleanly.

---

## 5. Role B Verifier Repair (Post-Role C Final Gate Adjudication)

Addressed both verifier defects reported in `C-FINAL-REPORT.md` / `C-FINAL-DGX.json`:

1. **Blocker 1 — NumPy 2.x `np.bool_` JSON Serialization Crash (`tests/verify_all.py`)**:
   - Added recursive `_to_jsonable(...)` and `_json_default(...)` helpers converting `np.bool_`, `np.integer`, `np.floating`, `np.ndarray`, and `Path` (including NumPy scalar dict keys) inside `CaseRecorder.add(...)` and the final `json.dump(..., default=_json_default)` write.
   - Coerced all candidate metric comparisons in `unit_dice_evaluation_and_ranking` with `float(...)` and wrapped all boolean flags (`c3_omitted`, `c1_ok`, `c2_fn_ok`, `ranks_ok`, fingerprint checks, etc.) in Python `bool(...)`. Also accepted `(list, tuple, np.ndarray)` for `target_spacing` in `_check_fingerprint_accuracy`.
   - Verified with a regression test inside `bmebench-base-neuro-signal:arm64` (NumPy 2.5.5) where `evaluate_case_arrays` returns `np.int64` keys and `np.float64` values (`abs(np.float64(0.0) - 0.0) <= 1e-4` -> `np.bool_`): serialized cleanly to JSON with zero errors.
2. **Blocker 2 — Undocumented `"skip"` Substring Trap (`tests/verify_all.py`)**:
   - Removed `d_skip` (`m_skip_me`) and the undocumented `"skip"` path-exclusion assertion from `unit_ensemble_model_combinations`, strictly aligning with `CONTRACT.md` §4.3 (retaining `d_bad` incompatible `seg_info.json` exclusion, `C(3,2)+C(3,3)=4` combinations, and exact subset probability averaging).
   - Verified with a contract-compliant candidate (`Path(d).is_dir()` without `"skip"` filtering) passing `unit_ensemble_model_combinations`, while starter `nop` still fails (`max_subset_diff = 0.208333`).
3. **Hygiene**:
   - Added `export PYTHONDONTWRITEBYTECODE=1` to `tests/test.sh` and removed `tests/__pycache__` (`0` `__pycache__` directories, `0` leaks).
4. **Fresh Native Harbor 0.28.0 Re-Verification**:
   - **Harbor `oracle`**: `reward.txt = 1.0`, `28/28` cases passed, `0` exceptions, `elapsed_sec = 285.81s` (under host load average `14–27`; `148.27s` unloaded), peak RAM `1.1929 GiB` (`<= 3.0 GiB`), `0/61` determinism mismatches, all pooled clinical metrics identical (`S1 DSC = 0.7405`, `S1 NSD = 0.6431`, `S1 Rank = 1.9634`, `S1 HSD = 5.2660 mm`, `S1 NAVE = 0.3716`, `S2 DSC = 0.7665`, `S3 DSC = 0.7690`, `S1 PE DSC = 0.7164`).
   - **Harbor `nop`**: `reward.txt = 0.0`, `3/28` cases passed (`25/28` failed), `0` exceptions, `elapsed_sec = 129.69s`.

- Status: **`ready_for_c`**.
