# Role C Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-259-medicalphysi-tumor-aware-recurrent`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (CPU-only evaluation per `CONTRACT.md`, `gpus = 0`)
- **Verdict**: `ready_for_luna`
- **Score**: `95 / 100`
- **Real Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification (PASS)

- **Publication Year & Venue**: `seed_spec.json` and `PROVENANCE.md` verify `pub_year = 2025` (*Medical Physics* 52(2), 938–950, DOI `10.1002/mp.17536`, PubMed `39589333`).
- **Local Full-Text Artifacts**:
  - `authoring/bme-259-medicalphysi-tumor-aware-recurrent/paper.pdf`: valid PDF 1.5 (`5,071,538` bytes, `18` pages via `pdfinfo`).
  - `authoring/bme-259-medicalphysi-tumor-aware-recurrent/paper.txt`: exists on disk, `46,182` chars (`>= 14,000` chars).
- **Upstream Repository**:
  - `authoring/bme-259-medicalphysi-tumor-aware-recurrent/upstream-repo/` exists on disk with exact `HEAD` commit `07ac5680f4f2d3eeacf2e4af4de53d45566cc346` matching `seed_spec.json` and `PROVENANCE.md`.
- **Provenance Mapping & Critical-Path Integration**:
  - `PROVENANCE.md` maps Paper Sections II, Fig. 2, II.A Eq. 1, II.B Eqs. 2–9, and II.C–E / III.C directly to exact files and line ranges in `upstream-repo/` (`inference.py`, `voxelmorph/torch/networks.py`, `voxelmorph/torch/layers.py`, `voxelmorph/torch/losses.py`, `voxelmorph/py/utils.py`, and `weight/Tracer_weight.pt`).
  - Verified runtime source code on the critical execution path:
    - `environment/backbone.py`: extracts upstream `ConvBlock`, `ConvLSTM3D`, and `EncoderDecoder`.
    - `environment/layers.py`: extracts upstream `SpatialTransformer`, `VecInt` (7-step scaling-and-squaring), and `ResizeTransform`.
    - `environment/networks.py`: runs two recurrent mask-conditioned 3D CT steps and exposes `Registration.advance` and `Registration.refine`.
    - `environment/parameters.f32`: raw little-endian float32 (`4,107,084` bytes = `1,026,771` pretrained parameters from upstream `weight/Tracer_weight.pt`, zero serialization metadata).
  - `tests/verify.py` enforces exact SHA-256 immutability of `backbone.py`, `layers.py`, `parameters.f32`, and the 1,767-byte prefix of `networks.py`, plus anti-override equivalence checks on `Registration.forward` and `Registration.advance`. Role B proved `standalone_bypass = 0.0` (`15/115`, failing 13 families).

---

## 2. Day-1 Anonymity & Hygiene Check (PASS)

- **Public Surface Integrity**: All 9 public files (`instruction.md`, `task.toml`, `environment/*`) match `PUBLIC-HANDOFF.md` SHA-256 hashes identically. No task-root `README.md` exists.
- **Recursive Text Scan (`tasks/bme-259-medicalphysi-tumor-aware-recurrent/`)**: Zero occurrences of paper title, authors, venue, DOI, arXiv/bioRxiv/PubMed IDs, GitHub/GitLab URLs, upstream repo/project names (`tracer`, `voxelmorph`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary Strings Scan (`environment/parameters.f32`)**: Zero provenance, path, pickle, or username strings.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Container & Runtime Discipline**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and copies only local files with 100% offline deterministic execution.
  - Peak RSS on Harbor oracle run: `843.22 MB` (`<= 3072 MB` = 3 GiB), `0` GPU VRAM used.
- **Authentic Biomedical Engineering Computation**:
  - Genuine 3D medical image computing problem: inter-patient thoracic CT residual diffeomorphic registration with unpaired lung masses, conditioned on a frozen 3D ConvLSTM-UNet recurrent model and coupled bidirectional `pull`/`push` stationary velocity field integration (`VecInt` with 7 squarings).
  - Evaluates authentic radiological/biomechanical criteria: healthy anatomy & vascular/airway landmark alignment (mm), perilesional shell localization (mm), soft & binary lung overlap, Jacobian determinant diffeomorphism safety (`[0.15, 3.2]`), bidirectional native lesion rigidity (`|det J - 1| + 0.5 ||J^T J - I||_F`), and healthy-tissue bending energy.
  - Neither an offline stdin/stdout JSONL puzzle nor a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **No Algorithm Recipe Leak**: `instruction.md` and `environment/CONTRACT.md` specify the interface, physical coordinate system, service numerics, evaluation population, metric formulas, and thresholds cleanly without leaking closed-form solver recipes or oracle hyperparameters.
- **Oracle Integrity (`solution/solve.sh` + `solution/refine.py`)**:
  - `solve.sh` only replaces `def refine` onward in `/workspace/networks.py` with `refine.py`. Does not access `/tests/` or mutate frozen files/parameters.
  - `refine.py` performs legitimate inference-time multiscale symmetric registration with intensity calibration, spatial bias modeling, curvature regularization, local lesion-support rigidity constraints, residual velocity factorization against frozen `(pull, push)`, and moving-coordinate reverse drift projection.
- **Wrong Controls & Strong Baselines (`authoring/.../b-controls/`)**:
  - Verified actual log artifacts under `b-controls/*/logs/`:
    - `nop`: `0.0` (`4/5`, fails `F00_integrity_contract`)
    - `standalone_bypass`: `0.0` (`15/115`, fails `R01–R12, F13`)
    - `decoupled_static`: `0.0` (`28/115`, fails `R01–R12, F13`)
    - `strong_competent_baseline` (Role B tuned multi-scale coarse-to-fine signed-LNCC + masked lesion exclusion + bending + fixed-lesion rigidity): `0.0` (`81/115`, passes 4/6 pooled axes but fails 12 families `R01, R03–R12, F13` on `lesion_dist = 0.08385 > 0.0142` and `bending = 0.06100 > 0.0596`)
    - `a_strong_baseline` (Role A L-BFGS multi-scale + rigid core projection): `0.0` (`84/115`, fails 12 families `R01, R03–R12, F13` on `lesion_dist = 0.03654 > 0.0142` and `bending = 0.06212 > 0.0596`)

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts (PASS)

All task files under `tasks/bme-259-medicalphysi-tumor-aware-recurrent/` were last modified prior to the Harbor oracle (`14:36:50`) and nop (`14:37:11`) runs.

- **Harbor `oracle`** (`synth/b-verify-jobs/bme-259-medicalphysi-tumor-aware-recurrent-oracle/bme-259-medicalphysi-tumor-aware__LUqEWoj`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`, `task_checksum: d25ad3e9963e684dbba621dd52e411b2c0a1f66f379fc271bbd7a4b3de348715`
  - `verifier/results.json`: `counts = {total: 115, pass: 115, fail: 0}`, all 15 family groups passed (`F00`, `F01`, `R01`–`R12`, `F13`), `runtime_sec = 20.976 s` (`28.6x` headroom vs `600 s`), `peak_rss_mb = 843.22 MB` (`<= 3072 MB`).
  - **Verified Oracle Headroom (`>= 15%` everywhere)**:
    - `normal_mm`: pooled `1.9506 <= 3.12` (`+37.48%`), worst regime `2.9916 <= 3.70` (`+19.15%`, `R12_combined_compound`)
    - `tubular_mm`: pooled `1.7708 <= 2.53` (`+30.01%`), worst regime `2.6965 <= 3.18` (`+15.20%`, `R12_combined_compound`)
    - `perilesional_mm`: pooled `2.5195 <= 4.75` (`+46.96%`), worst regime `3.2433 <= 5.95` (`+45.49%`, `R09_low_dose_noise`)
    - `lung_err`: pooled `0.001391 <= 0.00335` (`+58.48%`), worst regime `0.002208 <= 0.00430` (`+48.66%`, `R10_streak_artifacts`)
    - `lesion_dist`: pooled `0.008352 <= 0.0142` (`+41.19%`), worst regime `0.012464 <= 0.0220` (`+43.35%`, `R02_projected_overlap`)
    - `bending`: pooled `0.032664 <= 0.0596` (`+45.19%`), worst regime `0.046148 <= 0.0810` (`+43.03%`, `R10_streak_artifacts`)
- **Harbor `nop`** (`synth/b-verify-jobs/bme-259-medicalphysi-tumor-aware-recurrent-nop/bme-259-medicalphysi-tumor-aware__X38xMQW`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `4/5` passed, cleanly failed `F00_integrity_contract/networks_modified_from_starter`.

---

## 6. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`)

1. **Prefix & Service Replay (`F00` / `ref_advance_f32`)**:
   - Verified `networks.py.index(b"    def refine") == 1767` and prefix SHA-256 `f8e3bad6aacb3a0c0f72bed7036062bc664cf98a106576d6d093c82534572aac` match `verify.py` constants identically.
   - `ref_advance_f32` (`pos + warp(pull, pos)`, `push + warp(neg, push)` with 7 squarings, `align_corners=True`, `padding_mode="border"`, `[2, 1, 0]` coordinate flip for `(X, Y, Z)` -> `grid_sample`) matches `layers.py`, `networks.py`, and `CONTRACT.md` exactly.
2. **Jacobian Determinant & Lesion Rigidity (`jacobian_f64` / `score_pair`)**:
   - `np.gradient(u[i], axis=j, edge_order=1) + delta_ij` implements centered differences `/2` in interior and first-order one-sided differences on boundaries with output component by row and input axis by column.
   - `|det(J) - 1| + 0.5 * ||J^T J - I||_F` matches `CONTRACT.md` exactly; safety bounds `[0.15, 3.2]` checked over full lattice in both directions; separate native lesion distortion means checked `<= 0.045`.
3. **Evaluation Masks, Lung Overlap & Bending Energy (`score_pair` / `bending_f64`)**:
   - `interior[2:30, 2:30, 2:30]` (`2..29` inclusive), `d = min(df, W(dm, r))`, `H`, `R`, `V`, `S`, `C`, soft lung error `1 - 2 sum(A Lf) / sum(A^2 + Lf^2)`, binary lung Dice at `>= 0.5` (`>= 0.80`), and unscaled second-difference Frobenius bending norm over `C` (using neighbors outside `C`) match `CONTRACT.md` word-for-word.
   - All 6 pooled limits and 6 per-regime limits match `CONTRACT.md` identically with inclusive `<=` comparisons.

*(Minor non-blocking observation: `B-REPORT.md` quoted `23.323 s` / `846.95 MB` and `14 Families` from an earlier run summary, while the final Harbor `results.json` recorded `20.976 s` / `843.22 MB` and 15 family keys `F00, F01, R01–R12, F13` with identical `115/115` pass counts and identical 6-decimal metrics.)*

---

## 7. Final Decision

All hard-reject gates (full-text 2025 paper + pinned official repo integration, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut & fairness, valid native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts, strong-baseline discrimination, and `>= 15%` headroom) pass with **0 real defects**. Approved as **`ready_for_luna`** (`score: 95`).
