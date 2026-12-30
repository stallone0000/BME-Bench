# Role B Blind Independent Verifier Report (Round 1)

**Task ID:** `bme-139-miccai-distilling-temporal-coheren` (`T03_MIC`, `imaging-gpu` / offline CPU verifier)
**Verdict:** `ready_for_c`

## 1. Pre-Check & Real-BME-Systems Authenticity Audit

1. **Blind Independence**: All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited first without reading `solution/` or Role A's received `tests/` (backed up unread to `authoring/bme-139-miccai-distilling-temporal-coheren/b-r1-received-tests/`). The hidden verifier (`tests/phantom.py`, `tests/verify.py`, `tests/worker.py`, `tests/test.sh`, `tests/sources.sha256`) was designed, implemented, and frozen strictly from `CONTRACT.md` before evaluating `solution/`.
2. **Public Hash & Anonymity Verification**:
   - All 13 public file SHA-256 digests match `PUBLIC-HANDOFF.md`.
   - Zero provenance, paper title, author, venue, DOI/arXiv/GitHub URL, local username, hostname, or mirror leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
   - `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64` and retains the default root user required by Harbor Codex.
3. **Real-BME-Systems Authenticity**:
   - Grounded in the upstream ultrasound temporal-coherence distillation stack (`src/utils/util.py`, `src/utils/losses.py`, `src/engine.py`, `src/pipeline.py`, `src/utils/ultrasound_flow.py`, `src/train.py`).
   - Enforces immutable upstream adaptation (`src.engine.adapt` with 24-channel `acoustic_gate`-expanded residual head, `BCEDiceLoss`, knowledge distillation, residual-weighted temporal consistency, and foreground/background prototype alignment) and single-frame unseen deployment (`src.engine.deploy`).
   - `CONTRACT.md` has zero ambiguity or hidden tie-breaks; all array shapes, coordinate/sign conventions (`np.gradient(flow, axis=(2, 3))`, `align_corners=True`), Betti operational definitions, causality tolerances, and 6-axis ceilings are explicitly specified.

## 2. Independent Hidden Verifier Architecture (`tests/`)

The frozen hidden verifier (`b-r1-freeze.sha256`) runs entirely inside the main Harbor container offline (`network_mode = "no-network"`, `2` CPUs, `4 GiB` RAM, `600 s` timeout) with clean temporary cleanup (`trap cleanup EXIT`) and no custom Landlock/seccomp rules:

- **Snapshot & Anti-Bypass Isolation (`tests/verify.py`, `tests/worker.py`)**:
  - Verifies all 8 Python files under `/workspace/src/` are regular files (no symlinks), the 6 immutable modules match starter SHA-256 hashes (`tests/sources.sha256`), and both editable modules (`src/utils/ultrasound_flow.py`, `src/train.py`) differ from starter.
  - Copies only those 8 files into a read-only (`0555`/`0444`) temporary snapshot and executes `src.pipeline.calibrate` inside an unprivileged `nobody` worker (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `cv2.setNumThreads(1)`, `torch.set_num_threads(1)`, RNG seeds reset to `0` before every call) over a dedicated binary IPC descriptor.
  - Monitors combined verifier + worker RSS against the `3072 MiB` budget and audits cross-case determinism/independence.
- **12 Independent Clinical/Physical Regimes (`tests/phantom.py`, `12 x 8 = 96` cases)**:
  1. `nominal_sweep`: physiological 3D elevation sweep, mild posterior median sulcus, moderate indentation/shadows/bias.
  2. `strong_probe_indentation`: localized non-polynomial posterior probe-tip indentation with lateral bulging.
  3. `fascial_shear_sliding`: smooth differential shear/sliding across exterior periprostatic fascia.
  4. `large_motion_speckle_decorr`: inter-frame motion exceeding a speckle cell with accelerated 3D elevation speckle decorrelation.
  5. `concave_bilobar_evolution`: pronounced evolving posterior median-sulcus concavity and rapid cross-section shape/area evolution.
  6. `abrupt_coupling_shift`: sharp mid-sweep acoustic-coupling/gain step shift in B-mode and frozen model logits.
  7. `deep_moving_shadows`: deep moving acoustic shadow cones activating strong `acoustic_gate` contrast.
  8. `exterior_double_echo`: locally stronger parallel exterior reverberation return outside the gland (`Z < 0`) without dark-to-bright parenchymal transition.
  9. `stationary_ringdown_clutter`: probe-stationary near-field reverberation and ring-down clutter anchored in sensor coordinates `(x, y)`.
  10. `flip_asymmetric_bias`: strong directional flip-asymmetric error modes with randomized case-specific opposite scaling (`alpha_flip in [0.55, 1.45]`) plus acoustic-gated bias.
  11. `low_snr_high_attenuation`: elevated electronic noise and steep depth attenuation.
  12. `compound_adversarial`: simultaneous combination of all biomechanical, acoustic, topological, and bias stressors.
- **124 Mandatory Checks (`reward.txt = 1.0` iff `124/124` pass)**:
  - `2` snapshot integrity checks (`snapshot_immutable_files`, `snapshot_editable_files`).
  - `96` per-case hard-barrier checks (dtype/shape/finiteness/range, diffeomorphic Jacobian `det(J) in [0.55, 1.55]`, 4-connected deployment Betti invariance `beta_0 = 1, beta_1 = 0`, volume conservation `||M|/|G| - 1| <= 0.10`, worst-frame overlap `<= 0.065`).
  - `12` strict causality audits across all 12 regimes testing **both** future-frame perturbation (including `c = 0` auditing `soft[0]`) **and** prefix truncation (`T_trunc = c + 1 >= 2`) with `max diff <= 1e-5`.
  - `1` determinism & case-independence re-execution check.
  - `1` RSS memory budget check (`<= 3072 MiB`).
  - `6` pooled SLA checks + `6` every-regime SLA checks matching `CONTRACT.md`.

## 3. Independent Wrong-Control Discrimination Matrix

Six private controls stored under `authoring/bme-139-miccai-distilling-temporal-coheren/b-controls/r1/` were evaluated against the frozen verifier inside `bmebench-b-bme-139-miccai-distilling-temporal-coheren:verify`:

| Control | Description | Reward | Pass / Total | Motion (<=0.151) | Strain (<=0.0195) | Supervision (<=0.0390) | Overlap (<=0.0158) | Flicker (<=0.0430) | Tail (<=0.152) | Key Failure Modes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `c1_nop` | Untouched starter workspace | `0.0` | 15 / 124 | 0.3559 | 0.0814 | 0.1806 | 0.0735 | 0.2044 | 0.4947 | Unchanged editable files, 96/96 barriers, 12/12 SLAs |
| `c2_standalone_bypass` | Edits immutable `src/engine.py` + zero flow | `0.0` | 0 / 2 | — | — | — | — | — | — | Blocked immediately by snapshot SHA-256 integrity check |
| `c3_decoupled_naive` | Causal Farneback + diffeo clamp + flip-avg EWMA | `0.0` | 50 / 124 | 0.1454 | 0.0256 | 0.1145 | 0.0371 | 0.1040 | 0.2712 | 5/6 pooled SLAs, 6/6 regime SLAs, 63 Betti/vol barriers |
| `c4_strong_baseline` | Causal log-texture quadratic IRLS flow + 12-ch RLS + SDF EWMA | `0.0` | 110 / 124 | **0.2010** | **0.0265** | **0.0746** | **0.0171** | **0.0560** | 0.1432 (reg **0.2326**) | Fails 5/6 pooled SLAs, 6/6 regime SLAs, 3 Betti/vol/worst-ov barriers |
| `c5_round0_winner` | Archived Round 0 non-causal full-sweep polynomial + bidirectional smoothing | `0.0` | 59 / 124 | **0.2697** | **0.0279** | **0.1114** | **0.0314** | **0.0900** | **0.2326** | Fails **12/12 causality audits**, 6/6 pooled SLAs, 6/6 regime SLAs, 41 barriers |
| `c6_very_strong_24ch` | Causal quadratic IRLS flow + **24-ch acoustic-gated RLS** + SDF EWMA (no B-spline / no capsule DP) | `0.0` | 117 / 124 | **0.2010** | **0.0265** | **0.0525** | 0.0111 | 0.0398 (reg **0.0588**) | 0.0975 | Fails 4 competing axes (Motion -33%, Strain -36%, Supervision -35%, Regime Flicker -13%) |

All 6 wrong controls—including two genuinely strong, bug-free causal baselines (`c4` and `c6`) and the archived Round 0 winning strategy (`c5`)—score `0.0`.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` with `0` exceptions on both baselines:

- **Harbor `oracle`**: `reward.txt = 1.0`, `124 / 124` checks passed, verifier runtime **`102.66 s`** (`timeout_sec = 600.0 s` -> **`5.84x` >= `4x` timeout margin**), peak RSS **`1552.02 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `15 / 124` passed (`109` failed), verifier runtime `50.58 s`, peak RSS `1498.07 MiB`.

### Oracle vs Strong Baseline vs Ceilings (Harbor `oracle` Run)

| Axis | Pooled Ceiling | Oracle Pooled | Pooled Headroom | Regime Ceiling | Oracle Worst Regime | Worst-Regime Headroom | `c4` Strong Baseline (Pooled / Worst) | `c6` 24-ch Baseline (Pooled / Worst) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Motion | `0.1510` | `0.126035` | **+16.53%** | `0.1900` | `0.135378` (`fascial_shear_sliding`) | **+28.75%** | `0.2010` / `0.3027` (FAIL) | `0.2010` / `0.3027` (FAIL) |
| Strain | `0.0195` | `0.016336` | **+16.22%** | `0.0294` | `0.023703` (`fascial_shear_sliding`) | **+19.38%** | `0.0265` / `0.0394` (FAIL) | `0.0265` / `0.0394` (FAIL) |
| Supervision | `0.0390` | `0.026739` | **+31.44%** | `0.0510` | `0.031622` (`exterior_double_echo`) | **+38.00%** | `0.0746` / `0.0839` (FAIL) | `0.0525` / `0.0554` (FAIL) |
| Overlap | `0.0158` | `0.006301` | **+60.12%** | `0.0216` | `0.010255` (`compound_adversarial`) | **+52.52%** | `0.0171` / `0.0279` (FAIL) | `0.0111` / `0.0180` |
| Flicker | `0.0430` | `0.026838` | **+37.59%** | `0.0520` | `0.037986` (`compound_adversarial`) | **+26.95%** | `0.0560` / `0.0841` (FAIL) | `0.0398` / `0.0588` (FAIL) |
| Tail | `0.1520` | `0.061763` | **+59.37%** | `0.2020` | `0.098154` (`compound_adversarial`) | **+51.41%** | `0.1432` / `0.2326` (FAIL) | `0.0975` / `0.1552` |

Every pooled and every-regime continuous axis satisfies `>= 15%` oracle headroom, with the binding biomechanical axes (Motion `+16.53%`, Strain `+16.22%`, worst-regime Strain `+19.38%`) squarely in the `15%–24%` sweet spot. Temporary Docker image `bmebench-b-bme-139-miccai-distilling-temporal-coheren:verify` was removed cleanly.
