# Role B Independent Verifier & Adversarial Validation Report

- **Task ID**: `bme-293-miccai-scribbledose-scribble-guide`
- **Theme / Stack**: `T10_TDST` / `physics-robotics` (CPU, `bmebench-base-physics-robotics:arm64`, default root user)
- **Status**: `ready_for_c`

## 1. Pre-Check & Authenticity Audit

1. **Day-1 Anonymity & Provenance Hygiene**:
   - All 9 agent-visible files (`instruction.md`, `task.toml`, `environment/{Dockerfile,CONTRACT.md,boundary.py,engine.py,guidance.py,prototype.py,smoke.py}`) match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.
   - Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in any agent-visible file or in `tests/`.
   - Upstream MIT `LICENSE` is retained verbatim exclusively inside private `tests/LICENSE`.
   - Zero symlinks or archives exist in `tasks/bme-293-miccai-scribbledose-scribble-guide/`.
2. **Real-BME-Systems Authenticity**:
   - Executes directly through the pinned upstream 3D radiotherapy scribble-guided dose prediction operators: `PrototypeHead3D` (unit-normalized masked class prototypes at temperature 0.25), 3D Sobel `extract_prob_boundary` / `extract_supervoxel_boundary` + `gaussian_blur_3d`, and dual-scale `Guidance` (target promotion / organ suppression sigmoid gain + trilinear resize) coupled to two-scale isotropic Gaussian spatial spread (`1.85 mm`, weight `0.52`; `3.6 mm`, weight `0.45`).
   - `CONTRACT.md` is unambiguous, mathematically complete, and fully deterministic.

## 2. Independent Hidden Verifier Architecture (`tests/`)

Built strictly from `CONTRACT.md` prior to inspecting `solution/` or `A-REPORT.md`:

- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), creates `/logs/verifier`, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, cleans temp files via `trap cleanup EXIT`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/timeout.
- `tests/worker.py`: Single persistent Python 3 worker spawned in `/workspace` over dedicated binary IPC pipes (`pass_fds`, immune to candidate stdout/stderr), running under `torch.no_grad()`, `torch.use_deterministic_algorithms(True)`, `torch.set_num_threads(2)`, resetting `torch.manual_seed(0)` and `np.random.seed(0)` before every `encode`. Strictly validates array types, shapes, `float32` dtype, finiteness, and inclusive bounds on every call.
- `tests/run_verifier.py`: Parent verifier process isolated from candidate code. Verifies exact SHA-256 of frozen files (`engine.py`, `boundary.py`) and frozen headers through `# Editable extension` (`prototype.py`, `guidance.py`) before and after execution; loads ONLY verified frozen upstream operators into an isolated namespace so candidate monkey-patching cannot bypass `PrototypeHead3D`, `extract_prob_boundary`, `Guidance`, or `spread`. Scores every case in `float64` with zero rounding or tolerance.
- `tests/phantoms.py`: Deterministic generator producing **12 clinical/physical stress regimes × 16 cases = 192 independent `16×36×36` anisotropic CT phantoms** (`spacing = (2.45–3.30, 2.0, 2.0)` mm) with CT-only SLIC oversegmentations (`cells`), compact/lobulated enhancing targets `T`, curved tubular organs `O` traversing all 16 axial slices, interior axial strokes with unmarked slices, high-HU bone and same-contrast background distractors, smooth 3D shading bias, PSF blur, correlated CT noise, and streak/banding artifacts.

### Verifier Check Families (`212` Total Mandatory Checks)

- **`F00_integrity_and_contract` (7 checks)**: `frozen_files_pre`, `public_smoke_cli`, `worker_startup`, `smoke_shape_worker` (`(10, 16, 16)` shape support), `determinism_and_order_invariance` (reversed-order re-evaluation in the same persistent worker), `frozen_files_post`, `resource_budget` (`<= 3072 MiB` combined peak RSS, `<= 570 s`).
- **`R01`–`R12` (12 regimes × 16 cases + 12 regime SLAs = 204 checks)**:
  - `R01_nominal`, `R02_tight_abutment`, `R03_lobulated_target`, `R04_small_compact`, `R05_curved_narrow_oar`, `R06_sparse_strokes`, `R07_low_contrast_noise`, `R08_bias_offset`, `R09_similar_distractors`, `R10_blur_thick_slice`, `R11_artifacts_streaks`, `R12_combined_compound`.
  - Per-case hard constraints: stroke argmax match (first channel wins ties), `max_dose <= 1.30`, `oar_mean <= 0.125`, `D95 >= 0.745`, `mean_T > oar_mean`.
- **`F13_pooled_sla` (1 check)**: Unweighted mean of the 12 regime vectors against all 5 pooled ceilings (`structure <= 0.073`, `cold <= 0.035`, `hot <= 0.0318`, `organ <= 0.151`, `spill <= 0.67`).

## 3. Discrimination Matrix (6 Independent Wrong Controls vs Oracle)

All wrong-control scripts live privately under `authoring/bme-293-miccai-scribbledose-scribble-guide/b-controls/`.

| Candidate | Reward | Checks Passed | Regimes Failed | Pooled Structure (`<=0.073`) | Pooled Cold (`<=0.035`) | Pooled Hot (`<=0.0318`) | Pooled Organ (`<=0.151`) | Pooled Spill (`<=0.67`) | Failure Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `01_nop` (starter) | **0.0** | 4 / 212 | 12 / 12 | N/A | N/A | N/A | N/A | N/A | `NotImplementedError` in `encode`/`refine`/`decode` |
| `02_standalone_bypass` | **0.0** | 0 / 2 | N/A (halted) | N/A | N/A | N/A | N/A | N/A | Caught immediately by `frozen_files_pre` SHA-256 check |
| `03_decoupled_static` | **0.0** | 7 / 212 | 12 / 12 | 0.8385 (FAIL) | 0.4659 (FAIL) | 0.0629 (FAIL) | 0.0631 | 1.5864 (FAIL) | Raw CT prototypes + static proportional dose fails 4/5 axes & 12/12 regimes |
| `04_strong_competent_baseline` | **0.0** | 122 / 212 | 12 / 12 | 0.0477 | 0.1787 (FAIL) | 0.0533 (FAIL) | 0.0792 | 0.2061 | Competent 3D bias-corrected seeded seg + morphological rim / OAR guard / 3-step residual dose fails `cold` & `hot` in 12/12 regimes |
| `05_strong_dose_weak_seg` | **0.0** | 7 / 212 | 12 / 12 | 0.8133 (FAIL) | 0.0670 (FAIL) | 0.0499 (FAIL) | 0.3636 (FAIL) | 18.1076 (FAIL) | Coupled inverse dose + intensity-only prototypes fails 5/5 axes & 12/12 regimes |
| `06_strong_inverse_symmetric` | **0.0** | 160 / 212 | 12 / 12 | 0.0477 | 0.1729 (FAIL) | 0.0676 (FAIL) | 0.0552 | 0.1860 | Competent 3D bias-corrected seg + 35-step Nesterov exact-adjoint inverse with symmetric L2 loss fails `cold` & `hot` in 12/12 regimes |
| **Harbor `oracle`** | **1.0** | **212 / 212** | **0 / 12** | **0.0271** | **0.0222** | **0.0236** | **0.1117** | **0.5449** | **100% pass across all integrity, case, regime, and pooled checks** |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `212 / 212` checks passed, verifier runtime **`63.535 s`** (`verifier.timeout_sec = 600.0` → **9.44×** timeout margin), combined peak RSS **`1355.02 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `4 / 212` checks passed, verifier runtime `11.061 s`, combined peak RSS `1311.00 MiB`.

### Oracle Continuous SLA Headroom (`100 * (1 - score / ceiling)`)

| Scope | Axis | Ceiling | Oracle | Headroom | Worst Regime (if per-regime) |
|---|---|---:|---:|---:|---|
| Pooled | Structure | 0.0730 | 0.02711 | **62.87%** | — |
| Pooled | Cold target | 0.0350 | 0.02222 | **36.51%** | — |
| Pooled | Hot & nonuniform | 0.0318 | 0.02360 | **25.79%** | — |
| Pooled | Organ exposure | 0.1510 | 0.11173 | **26.01%** | — |
| Pooled | Spill | 0.6700 | 0.54488 | **18.67%** | — |
| Worst Regime | Structure | 0.1010 | 0.06655 | **34.11%** | `R12_combined_compound` |
| Worst Regime | Cold target | 0.0510 | 0.02597 | **49.08%** | `R12_combined_compound` |
| Worst Regime | Hot & nonuniform | 0.0380 | 0.02579 | **32.13%** | `R12_combined_compound` |
| Worst Regime | Organ exposure | 0.2400 | 0.18763 | **21.82%** | `R02_tight_abutment` |
| Worst Regime | Spill | 0.7250 | 0.59641 | **17.74%** | `R04_small_compact` |

### Hard Case-Gate Extrema Across All 192 Hidden Cases (Oracle)

- `max_dose`: `1.06809 <= 1.30` (margin `0.23191`)
- `oar_mean`: `0.07775 <= 0.125` (margin `0.04725`)
- `D95`: `0.90614 >= 0.745` (margin `0.16114`)
- `mean_T > oar_mean`: `192 / 192`
- `stroke_match`: `192 / 192`

Note on blind calibration: on the very first blind Harbor oracle run (prior to inspecting `solution/`), the oracle already passed `210 / 212` checks (`60 / 60` regime ceilings and `5 / 5` pooled ceilings), failing a single case (`R11_artifacts_streaks_c15`) where unphysically high target contrast (`+74 HU` baseline + streaks + slice jitter = `+97.5 HU` above soft tissue) exceeded soft-tissue CT range, while pooled `organ` (`14.16%`) and `spill` (`11.86%`) were slightly tighter than the `>= 15%` headroom floor. Calibrating phantom contrast to realistic soft-tissue "tens of HU" (`30–54 HU`) and target radius/gap slightly brought every pooled and worst-regime axis cleanly above `17.7%` oracle headroom while keeping all 6 wrong controls firmly at `0.0`.
