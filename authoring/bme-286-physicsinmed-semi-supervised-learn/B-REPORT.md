# Role B Blind Independent Verification Report — `bme-286-physicsinmed-semi-supervised-learn`

## 1. Pre-Check & Task Authenticity Audit

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified `instruction.md`, `task.toml`, and all 7 files in `environment/` against `PUBLIC-HANDOFF.md` SHA-256 digests (all 9 hashes matched byte-for-byte). Zero paper titles, author/venue/DOI/arXiv/GitHub references, local usernames, hostnames, internal storage paths, or mirror URLs found.
- **Container & Harbor Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and disables bytecode writes.
- **Real-BME-Systems Authenticity**: Authentic quantitative nuclear medicine / internal radiation dosimetry inverse problem (2h diagnostic coronal PET projections -> 7.4 GBq $^{177}\text{Lu}$-like 0–480 h absorbed dose in Gy across 6 organs at risk: liver, combined kidneys, spleen, pancreas, combined salivary glands, bladder) tightly coupled to the upstream semi-supervised weak/strong domain-adaptation regression pipeline (`extract.py`, `training.py`, `data_load.py`, `model_load.py`).
- **Contract Consistency**: `CONTRACT.md`, `extract.py`, `training.py`, and `smoke.py` are mutually consistent (`48 + 48*4 + 80*2 = 400` acquisitions/cohort split into 4 chunks of `N = 100` plus a reversed strided 24-scan repeat probe `rows[::17][::-1]`; exact discrete Gaussian blur radius `floor(4*sigma + 0.5)`; exact `(0, 200]` Gy dose validity; exact inclusive `float64` pooled, per-site, and joint ceilings).

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-286-physicsinmed-semi-supervised-learn/tests/`)

Files shipped in `tests/` (leftover pre-existing files removed):
- `test.sh`: Executable Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread limits, cleans temporary files via `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `verifier_core.py`: Completely independent deterministic phantom, compartmental biokinetic, coronal PET forward simulator, and strict contract grader (no network access, fresh isolated `extract.py` subprocess per cohort, fixed RNG seeds).

### Hidden Check Families (89 Total Mandatory Checks across 15 Families)

1. **`integrity_interface` (10 checks)**:
   - Byte-identical SHA-256 verification of `extract.py`, `training.py`, and `smoke.py`.
   - Verification that both `data_load.py` and `model_load.py` exist and differ from starter stubs.
   - Clean execution of `smoke.py`.
   - `Dose_Data.__len__`, `Dose_Data.__getitem__` `(6, 56, 40, 3)` channel layout, `1 <= D <= 64`, `1 <= F <= 16`, finite real outputs, and strict input array immutability (`ct`, `pet`, `mask`, `exposure`, `sigma`, `floor`).
   - **Cross-batch & order independence**: encodes the same 24 scans standalone (`N = 24`) vs reversed inside an `N = 100` mixed batch containing 76 scans from a different site, verifying elementwise agreement within `1e-6 + 1e-5 * abs(first)`.
   - **Boundary stability**: low exposure (`0.35–0.5`), low floor (`0.05`), high exposure (`16.0`), high floor (`8.0`), sharp PSF (`(0.3, 0.3)`), and extreme anisotropic PSFs (`(2.8, 1.2)` and `(1.2, 2.8)`).
   - **Physical responsiveness (anti-bypass)**: scaling net PET signal by `2.5x` must produce a substantial encoding change (`mean_abs_delta > 1e-3`).
2. **12 Adversarial Clinical/Physical Site Families (72 checks = 12 sites × 6 checks: `bulk`, `small`, `tails`, `repeat`, `balance`, `joint <= 1.28`)**:
   Each site runs 2 independent cohorts (24 cohorts × 400 views + 24-scan repeat probe = 10,176 encoded views total) through fresh `python3 /workspace/extract.py` subprocesses and fresh runs of the unmodified `/workspace/training.py`:
   - `site_01_nominal` (`nominal_reference`): baseline multi-protocol reference vs deployment shift.
   - `site_02_low_counts` (`count_statistics`): count-starved deployment (`exposure = 0.70–1.15`, elevated floor).
   - `site_03_broad_anisotropic_psf` (`spatial_resolution`): wide anisotropic deployment blur (`sigma_r = 1.95–2.35`, `sigma_c = 1.45–1.85`).
   - `site_04_heavy_overlap` (`anatomical_overlap`): strong coronal ray overlap between liver, right kidney, and pancreas.
   - `site_05_strong_respiration` (`respiratory_motion`): frequent `±2` global shifts and differential `±2` intraperitoneal (`liver, spleen, pancreas`) vs retroperitoneal (`kidneys`) row motion.
   - `site_06_heavy_focal` (`focal_contamination`): elevated compact unsegmented abdominal focal uptake (`focal_rate = 1.8`, `amp = 18–42`).
   - `site_07_nonlinear_calibration` (`calibration_recovery`): strong opposite-sign organ recovery offsets (`0.76–1.26`), power-law concentration dependence (`gamma = 0.87–1.10`), and dead-time compression.
   - `site_08_renal_physiology` (`physiology_kinetics`): impaired renal clearance (`renal_scale = 0.62`), elevated circulating tracer (`bg_scale = 1.45`), altered kidney/bladder partition.
   - `site_09_high_floor_bg` (`background_floor`): elevated uniform floor (`3.0–5.5`) and high circulating soft-tissue background (`bg_scale = 1.55`).
   - `site_10_motion_and_overlap` (`coupled_motion_overlap`): coupled strong differential respiratory motion + heavy anatomical overlap.
   - `site_11_blur_and_focal` (`coupled_blur_focal`): coupled broad anisotropic PSF + heavy focal abdominal contamination.
   - `site_12_multistress` (`coupled_multistress`): simultaneous low counts, anisotropic PSF, `±2` global + differential respiratory shifts, focal uptake, overlap, and calibration shift.
3. **`pooled_sla` (5 checks)**: arithmetic mean across all 12 sites vs `CONTRACT.md` pooled ceilings (`bulk <= 7.4`, `small <= 20.7`, `tails <= 9.0`, `repeat <= 13.6`, `balance <= 10.5`).
4. **`resources` (2 checks)**: total verifier wall-clock `<= 600.0 s` and peak RSS `<= 3072.0 MiB` (`3 GiB`).

---

## 3. Independent Wrong-Control Discrimination Matrix

All control scripts are stored privately under `authoring/bme-286-physicsinmed-semi-supervised-learn/b-controls/` (never inside `tasks/`). Every control was evaluated inside the task Docker environment (`--rm --cpus=2`, 2-thread limits) against the exact frozen `tests/` verifier:

| Control | Description | Reward | Checks Passed | Pooled Metrics (`bulk / small / tails / repeat / balance`) or Failure Mode |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 5 / 8 | Fails `modified_data_load.py`, `modified_model_load.py`, `smoke_interface` |
| `ctrl2_bypass` | Standalone bypass ignoring PET signal (CT/mask volumes only) | **0.0** | 11 / 12 | Fails `physical_responsiveness` (`mean_abs_delta = 0.0`) |
| `ctrl3_naive_roi` | Floor/exposure-corrected mask-weighted ROI average (no PSF, motion, unmixing, or focal handling) | **0.0** | 23 / 84 | Exceeds `(0, 200]` Gy dose bound on `site_01_nominal` (`max = 336 Gy`) and fails across sites |
| `ctrl4_strong_competent` | Competent classical baseline: exact separable Gaussian PSF + 25-point global shift + 7-component ridge unmixing + 6-feature log-biokinetic encoder (omits differential respiratory motion & focal-robust IRLS) | **0.0** | 36 / 84 | Fails all 12 sites across `bulk`, `tails`, `balance`, `joint`, and overflows `(0, 200]` Gy on `site_03` (`max = 3790 Gy`) |
| `ctrl4b_strong_no_resp` | Strong ablation WITH exact PSF + 25-point global shift + Poisson WLS + asymmetric focal-robust IRLS + 8-feature log-biokinetic encoder (ONLY omits differential abdominal respiratory motion) | **0.0** | 38 / 89 | `18.45 / 21.73 / 20.20 / 11.03 / 36.28` — fails **4/5 pooled SLAs** and **12/12 site families** |
| `ctrl4d_strong_no_blur` | Strong ablation WITH global + exact differential respiratory motion + Poisson WLS + focal IRLS + oracle 3-feature encoder (ONLY omits Gaussian PSF blur) | **0.0** | 64 / 89 | `10.59 / 21.28 / 12.92 / 11.56 / 15.00` — fails **4/5 pooled SLAs** and **10+ site families** |

Result: **6/6 independent wrong controls failed (`0.0`)**, proving that genuine multi-mechanism biomedical physics modeling (exact PSF deconvolution, global + differential abdominal respiratory registration, joint 7-component unmixing, focal-robust variance weighting, and log-biokinetic representation) is required.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Harbor Exceptions | Reward | Checks Passed | Verify Wall Time | Timeout Headroom (`600 s`) | Peak RSS (`<= 3072 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | 0 | **1.0** | 89 / 89 | **23.878 s** (extract 15.05 s, train 2.16 s) | **25.1×** (`>= 4×`) | **743.74 MiB** |
| `nop` | 0 | **0.0** | 5 / 8 | 0.239 s | — | 60.59 MiB |

### Oracle Pooled SLA & Worst-Site Headroom Table

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Worst Site Value | Site Ceiling | Site Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `bulk` | **5.5287** | 7.4 | **25.29%** | 6.3193 (`site_12`) | 10.138 | 37.67% |
| `small` | **11.4126** | 20.7 | **44.87%** | 14.9099 (`site_11`) | 28.359 | 47.42% |
| `tails` | **5.8463** | 9.0 | **35.04%** | 7.8458 (`site_11`) | 14.4 | 45.52% |
| `repeat` | **6.0337** | 13.6 | **55.63%** | 7.4284 (`site_12`) | 18.632 | 60.13% |
| `balance` | **6.1835** | 10.5 | **41.11%** | 7.4932 (`site_11`) | 14.385 | 47.91% |
| `site_joint` (max) | — | — | — | **0.7238** (`site_11`) | 1.28 | **43.45%** |

All mandatory checks pass with clean `>= 25%` pooled headroom and `>= 37%` worst-site headroom. Docker verification image `bmebench-b-bme-286-physicsinmed-semi-supervised-learn:verify` was cleaned up with zero orphaned containers.

**Verdict: `ready_for_c`.**
