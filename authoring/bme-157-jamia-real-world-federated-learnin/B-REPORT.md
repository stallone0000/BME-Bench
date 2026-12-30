# Role B Blind Independent Grader & Verification Report (Post-Repair Verification)

**Task ID:** `bme-157-jamia-real-world-federated-learnin` (`T11_BHI`, stack: `neuro-signal`, `linux/arm64`)  
**Disposition:** **`ready_for_c`** — Native Harbor 0.28.0 `oracle` passes **47 / 47 (`reward = 1.0`)** with **`+17.50%` to `+27.68%` fair headroom** across all 12 quantitative SLAs, `0` exceptions, `61.14 s` verify time (**19.6×** below the `1200 s` timeout), `2.17 GiB` peak RSS (`<= 3.0 GiB`), while native Harbor `nop` and all **5 independent wrong discrimination controls** (including `strong_competent_baseline` and archived `r0_winner`) fail **`0.0`**.

---

## 1. Blind Pre-Check & Authenticity Audit

All 20 agent-visible files (`instruction.md`, `task.toml`, `environment/**`) were audited against `PUBLIC-HANDOFF.md` prior to inspecting `solution/`:
- **SHA-256 Integrity:** All 20 public files match `PUBLIC-HANDOFF.md` byte-for-byte:
  - `environment/fedrad/runtime/local_backend.py`: `2d389c4e3a41a644d2d931c922a58090fb57ff6b8685a67f89274d6d3832fc6f`
  - `environment/CONTRACT.md`: `a6a4f9ffcdc59609bc4dd2c6f46cbc9911a92613b74bca671affd92629447228`
  - `environment/smoke/run_smoke.py`: `a6d709dd47a3842b543a8f9741ea69dae7e0d12b89bb508ed9eb18d552760f8f`
- **Day-1 Anonymity & Zero Provenance Leaks:** Automated regex scan across all 20 public files found **0 hits** (zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs).
- **Docker & Runtime Hygiene:** `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/PyTorch defaults, and requires no GPU or internet (`allow_internet = false`).
- **Real-BME-Systems Authenticity:** Genuine offline multi-institutional federated 3D lung CT pathology segmentation platform built on Kaapana (`KaapanaFederatedTrainingBase`, `nnUNetFederatedTraining`, authenticated encrypted `.tar` store, `recovery_conf.json`, `fed_avg`, `fed_dc`) and nnU-Net pipeline (`seg_check.py`, `ensemble.py`, `dice_evaluation.py` with MONAI physical-spacing DSC/NSD/HSD/NAVE), coupled with causal site-local 3D nonrigid respiratory CT tracking (`respiratory.py::track_phase`).

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The hidden verifier consists of 5 self-contained modules (`test.sh`, `verify_suite.py`, `independent_generator.py`, `independent_metrics.py`, `phase_worker.py`) organized into **8 verification families (47 total hidden checks)** matching `CONTRACT.md` 1-to-1:

1. **`integrity_and_immutability` (3 checks):** Exact SHA-256 verification of read-only `/workspace/fedrad/runtime/local_backend.py`, `/workspace/CONTRACT.md`, and `/workspace/smoke/run_smoke.py`.
2. **`unit_seg_check_hazards` (3 checks):** Independent raw-site stress cohort testing cyclic label permutation (`Cons=3, GGO=1, PE=2`), nuisance label deletion (`VesselArtifact=4`), split non-overlapping multi-file masks (`segmentAttributes` + `seg_info`), and 10 quarantine hazards (`overlap`, `shape_mismatch`, `corrupt_nifti`, `nonfinite_ct`, `empty_mask`, `missing_meta`, `corrupt_meta`, `missing_seg`, `non3d_ct`, `nuisance_only`).
3. **`unit_federation_crypto_and_agg` (4 checks):** Non-mutating `fed_avg` across 2–4 active sites + positive-weight scalar checks; `fed_dc` strict derangement across 2–4 active sites on DC rounds and aggregation precedence on simultaneous DC+agg rounds; Round `-2` `extract_site_fingerprint` UTF-8 JSON size (`<= 8192 B`), no `"v"` key, no list `> 512`; `recovery_conf.json` restart preserving `federated_total_rounds` and `epochs_per_round`.
4. **`unit_ensemble_and_metrics` (3 checks):** `ensemble_model_combinations` with order-independent `seg_info.json` grouping, incompatible exclusion, `pred_min_combination=2` (`11` subsets) and `None` (`1` subset), exact renormalized subset averaging (`<= 1e-4`); `dice_evaluation` on anisotropic spacing `(2.2, 1.1, 1.5) mm` testing TP physical-mm HSD/NSD, empty-GT omission with FP predictions, and exact FN penalties (`0, 0, 260 mm, 20`); `compute_multi_site_ranking` with non-chaining `<= 1e-12` tie grouping.
5. **`six_deployments_fl_and_audit` (12 checks):** Six blinded compound deployments (`labelsTs` withheld from disk; `experiment_runner.evaluate_cohort_predictions` replaced with zero placeholder; independent `AuditedBackend` injected via `backend_factory`) exercising all 12 real-world clinical and infrastructure hurdles:
   - `dep1_scanner_aniso_fedavg`: multi-scanner gain/offset/ramp + extreme thin/thick anisotropy (`1.15–2.10 mm`) + fragmented auto cohort + raw hazards + `fedavg` + offline dropouts.
   - `dep2_rare_pe_silent_missing`: silent missing-`PE` protocols on 2 high-N sites + rare-`PE` isolation + straggler staleness (`lag=1,2`).
   - `dep3_class_asym_crash_recovery`: class-asymmetric corruption (`Cons<->GGO` swap + jitter on the clean rare-`PE` holder) + raw hazards + offline dropout + mid-run fatal crash (`crash_round`) requiring `recovery_conf.json` resumption.
   - `dep4_lowdose_disparity_feddc`: low-dose high-noise CT (`38–48 HU`) + scarce low-N (`n=3`) vs strong high-N (`n=8`) disparity with local phenotype shift + offline dropout + `feddc` (`dc_rate=1, agg_rate=2`).
   - `dep5_swap_overseg_straggler`: severe `Cons<->GGO` swap site + boundary over-segmentation site + offline dropout + straggler staleness (`lag=1,2`).
   - `dep6_compound_feddc_crash`: simultaneous scanner shift, thin/thick anisotropy, silent missing-`PE`, rare-`PE` isolation, low-dose noise, raw hazards, offline dropout, straggler staleness, `feddc`, and mid-run fatal crash recovery.
   - Verifies 100% authenticated encrypted transfers, zero privacy violations, all rounds `{-2..T}`, exact `seg_check_reports`, pooled `global_fingerprint` accuracy against exact centralized foreground voxels, all Scenario 1/2/3 NIfTI contracts, and exact exported `checkpoint_final.pth` zero-shot reproduction of both S2 and S3 `FL_leave_out` masks.
6. **`causal_respiratory_tracking` (6 checks):** 36 test scans × 9 phases = **324 irreversible causal phase commitments** executed in isolated one-shot forked workers (`phase_worker.py`, single-threaded BLAS, read-only arrays with SHA-256 immutability verification, empty working directory, `state <= 4096 B`, 45 s timeout), verifying `|pull_mm| <= 8.0 mm`, strict `J(pull_mm) > 0` everywhere on the unmodified field, smooth nonrigid motion (differential L/R excursion, localized expansion, shear, baseline drift, abrupt excursions), Newton-inverted correspondences (`38–52` pairs, `0.20–0.28 mm` localization noise, `16–24%` gross mismatches of `3.2–7.2 mm`), and sparse navigator CT planes (axial/coronal/sagittal, missed views, single and consecutive 2-phase all-NaN gaps) with independent per-phase gain/offset/3D shading/noise.
7. **`quantitative_sla_matrix` (12 checks):** All 12 exact `CONTRACT.md` §6 inclusive ceilings (6 pooled means + 6 worst-deployment maxima).
8. **`reproducibility_and_resources` (4 checks):** Full repeat of `dep3_class_asym_crash_recovery` with fresh reinjected backend verifying exact bit-for-bit identical masks across all scenarios/methods; replay of 6 selected respiratory phases in fresh launchers + one-shot workers verifying exact identical `pull_mm` and `next_state` bytes; Linux RSS budget `(RUSAGE_SELF + RUSAGE_CHILDREN) <= 3.0 GiB`; wall time `<= 1200 s`.

---

## 3. Native Harbor 0.28.0 Double Baseline & Discrimination Controls Matrix

All private wrong-control runners live strictly under `authoring/bme-157-jamia-real-world-federated-learnin/b-controls/` (`run_r2_controls.py`), never inside `tasks/`. Native Harbor 0.28.0 `oracle` and `nop` were executed via `harbor run -e docker`.

### Summary Matrix

| Run / Control | Mode | Reward | Checks Passed | Verify Time | Peak RSS | Key Failure Reason(s) |
|---|---|---:|---:|---:|---:|---|
| **`harbor_oracle`** | Harbor 0.28.0 | **1.0** | **47 / 47** | 61.14 s (1m20s total) | 2.17 GiB | None — **100% pass**, `0` exceptions, `+17.50%` to `+27.68%` headroom |
| **Control 1: `harbor_nop`** | Harbor 0.28.0 | **0.0** | **7 / 22** | 1.84 s (20s total) | 1.74 GiB | Fails `seg_check`, `fed_avg`, `fed_dc`, `ensemble`, `dice_eval`, crashes all 6 deployments |
| **Control 2: `standalone_bypass`** | Docker `--cpus=2` | **0.0** | **37 / 47** | 44.32 s | 1.98 GiB | Caught on all 6 deployments (`total_bytes_uploaded<=0`, missing rounds `-2..5`, missing fault audits) + fails `overlap` & `cumulative_occupancy` (4/12 SLAs) |
| **Control 3: `decoupled_static`** | Docker `--cpus=2` | **0.0** | **39 / 47** | 52.05 s | 2.17 GiB | Full oracle static FL passes static SLAs, but frame-by-frame CT-only rigid tracking fails **4 axes / 8 of 12 SLAs** (all respiratory/occupancy axes) |
| **Control 4: `strong_competent_baseline`** | Docker `--cpus=2` | **0.0** | **40 / 47** | 61.37 s | 2.17 GiB | Full bug-free oracle FL + 12-DOF IRLS affine + joint Gauss-Newton photometric shading tracker with temporal state; passes all unit/audit/static checks, fails **4 competing axes / 7 of 12 SLAs** (cum. occupancy pooled, EPE, log-J, unobserved CT) |
| **Control 5: `r0_winner` (Round 0 archive)** | Docker `--cpus=2` | **0.0** | **35 / 47** | 42.92 s | 1.88 GiB | Fails `overlap_pooled` (`-12.3%`), all 8 respiratory/occupancy SLAs, plus 3 unit checks (`recovery_conf`, `ensemble`, `ranking`) |

### Exact 12-SLA Quantitative Headroom & Discrimination Table

| Cost Axis (Agg) | Limit | Harbor `oracle` | Oracle Headroom | `strong_competent_baseline` | `decoupled_static` | `standalone_bypass` | `r0_winner` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overlap (pooled)** | `0.0655` | `0.047609` | **+27.32%** | `0.047609` (pass) | `0.047609` (pass) | `0.068244` (**FAIL -4.2%**) | `0.073529` (**FAIL -12.3%**) |
| **Overlap (worst)** | `0.0945` | `0.068345` | **+27.68%** | `0.068345` (pass) | `0.068345` (pass) | `0.124317` (**FAIL -31.6%**) | `0.093008` (pass) |
| **Boundary & volume (pooled)** | `0.174` | `0.141724` | **+18.55%** | `0.141724` (pass) | `0.141724` (pass) | `0.155963` (pass) | `0.161507` (pass) |
| **Boundary & volume (worst)** | `0.205` | `0.158009` | **+22.92%** | `0.158009` (pass) | `0.158009` (pass) | `0.184900` (pass) | `0.199721` (pass) |
| **Cum. occupancy (pooled)** | `0.063` | `0.048048` | **+23.73%** | `0.064529` (**FAIL -2.4%**) | `0.107307` (**FAIL -70.3%**) | `0.070042` (**FAIL -11.2%**) | `0.266766` (**FAIL -323.4%**) |
| **Cum. occupancy (worst)** | `0.083` | `0.068474` | **+17.50%** | `0.082315` (pass) | `0.132086` (**FAIL -59.1%**) | `0.136034` (**FAIL -63.9%**) | `0.324087` (**FAIL -290.5%**) |
| **Pathology EPE mm (pooled)** | `0.0875` | `0.068036` | **+22.24%** | `0.194827` (**FAIL -122.7%**) | `0.537251` (**FAIL -514.0%**) | `0.068036` (pass) | `0.986315` (**FAIL -1027.2%**) |
| **Pathology EPE mm (worst)** | `0.093` | `0.071121` | **+23.53%** | `0.210741` (**FAIL -126.6%**) | `0.613829` (**FAIL -560.0%**) | `0.071121` (pass) | `1.268653` (**FAIL -1264.1%**) |
| **Log vol change (pooled)** | `0.0152` | `0.012068` | **+20.61%** | `0.025803` (**FAIL -69.8%**) | `0.073971` (**FAIL -386.7%**) | `0.012068` (pass) | `0.073971` (**FAIL -386.7%**) |
| **Log vol change (worst)** | `0.0169` | `0.012895` | **+23.70%** | `0.029336` (**FAIL -73.6%**) | `0.088312` (**FAIL -422.6%**) | `0.012895` (pass) | `0.088312` (**FAIL -422.6%**) |
| **Unobserved CT HU (pooled)** | `23.6` | `18.372378` | **+22.15%** | `36.258954` (**FAIL -53.6%**) | `115.809827` (**FAIL -390.7%**) | `18.372378` (pass) | `200.173920` (**FAIL -748.2%**) |
| **Unobserved CT HU (worst)** | `24.6` | `19.097635` | **+22.37%** | `36.892435` (**FAIL -50.0%**) | `132.280541` (**FAIL -437.7%**) | `19.097635` (pass) | `221.337021` (**FAIL -799.7%**) |

---

## 4. Verification Summary & Hygiene Sign-Off

- **Harbor `oracle`:** `reward = 1.0` (`47/47`), `0` exceptions, `oracle_verify_sec = 61.14 s` (**19.6×** below `verifier.timeout_sec = 1200.0 s`), peak RSS = `2.1704 GiB <= 3.0 GiB`.
- **Harbor `nop`:** `reward = 0.0` (`7/22`), `0` exceptions, `1.84 s`.
- **Fair Oracle Headroom:** All 12 continuous SLAs have **`+17.50%` to `+27.68%`** headroom (`>= 15%` met across every single axis).
- **Wrong-Control Discrimination:** 5/5 independent wrong controls (`harbor_nop`, `standalone_bypass`, `decoupled_static`, `strong_competent_baseline`, `r0_winner`) score `0.0`.
- **Docker & Workspace Hygiene:** Temporary verification image `bmebench-b-bme-157-jamia-real-world-federated-learnin:verify` deleted; zero orphaned containers; zero private control scripts inside `tasks/`.
- **Status:** `ready_for_c`.
