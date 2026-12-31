# Role B Independent Blind Verification Report — `bme-318-medicalimage-a-latent-ode-approach`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `authoring/.../PUBLIC-HANDOFF.md`) were inspected before designing, calibrating, and freezing the complete hidden verifier (`tests/test.sh` and `tests/verify_submission.py`). `solution/` was never read during verifier construction.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero leaks of paper title, authors, venue, DOI, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All SHA-256 digests match `PUBLIC-HANDOFF.md` exactly.
- **Container & Base Image Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps default root user (required by Harbor), and enforces 2-thread BLAS/PyTorch limits.
- **Real-BME-Systems Authenticity**: Verified authentic biomedical inverse-problem architecture grounded in the upstream cardiac mesh Latent ODE decoder (`PhaseWarpModule`, `ODEFunc`, `SpiralConv`, `dynamics`, `anatomy`, `topology`, `decode`, and `measures.py` surface/acceleration/polyline-strain evaluators). Solving the task requires coupled biventricular posterior inference over 48 latent motion parameters `Z`, 10 zero-mean per-slice clock offset/modulation parameters `(d, e)`, 72 smooth 4-DOF breath-hold translation + in-plane rotation parameters, contour-level radial nuisance correlation along `fields[:, :, 0]`, and redescending/hierarchical rejection of unflagged whole-slice jumps, coherent short-arc outliers, and heavy-tailed point noise under persistent moving shadows and whole-contour dropout.
- **Contract Consistency**: `CONTRACT.md` specifies unambiguous shapes, exact metric definitions, hard physiological/clock invariants, pooled and per-regime limits, and isolation rules with zero contradictions.

## 2. Independent Hidden Verifier Design (`tasks/bme-318-medicalimage-a-latent-ode-approach/tests/`)
- **Entrypoint**: [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-318-medicalimage-a-latent-ode-approach/tests/test.sh) runs [verify_submission.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-318-medicalimage-a-latent-ode-approach/tests/verify_submission.py) in a fresh `mktemp -d` workdir cleaned up via `trap cleanup EXIT`, capping CPU threads to 2, always writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **Fresh Isolated Subprocess Execution**:
  1. Verifies exact SHA-256 integrity of `/workspace/graph.py`, `/workspace/measures.py`, and the exact 9,367-byte frozen prefix of `/workspace/modules.py` up to and including `# --- posterior extension ---`.
  2. Copies only regular non-symlink `*.py` files (excluding `_run.py`) into a read-only isolated directory (`0444` files, `0555` dir), writes `_run.py`, executes the candidate from an empty working directory (`run_cwd`, outside `/workspace`), and verifies post-run that no source files were modified or created.
  3. Ground truth never enters the candidate subprocess; only input `case` dicts are passed. Stdout is captured and asserted empty; peak RSS is checked against the `3 GiB` limit (`3072 MiB`).
  4. The parent process scores all predictions independently using its own clean copy of the verified starter `decode`, `topology`, and `measures` functions.

### Hidden Test Families (16 Families, 92 Mandatory Checks, 371 Forward Evaluations)
1. **`integrity_and_isolation`** (6 checks): Starter file/prefix SHA-256 preservation, read-only isolated source verification, zero stdout leakage, peak RSS `<= 3 GiB`.
2. **`interface_determinism_and_antibypass`** (7 checks): Single reused `PosteriorEncoder` instance return contract across all calls; clean zero-nuisance non-nominal inverse calibration (`Z != MEAN`, non-zero clocks, non-unit anatomy, `bpm=85`); 3 contract-valid boundary stress cases (`bpm=45, T=10` edge timestamps; `bpm=120, T=16`; heavy 65% single-slice frame dropout); shifted-`mean` anti-bypass sensitivity check; reversed-order determinism & cross-case state isolation across 6 diverse cases (`max |dZ| < 1e-9`, `max |dClk| < 1e-9`).
3. **`hard_physical_and_clock_invariants`** (1 check aggregating all 360 subjects): Per-subject enforcement of zero-mean clock columns (`< 1e-6`), clock magnitude (`<= 0.15`), minimum cavity volume (`>= 12 mL`), ejection fraction in `[0.10, 0.86]`, and strict non-inversion of all 144 face normals relative to ED (`dot(cross_t, cross_0) > 0.04 * ||cross_0||^2`) across all 32 phases and both chambers.
4. **12 Independent Hidden Acquisition Regimes (`R01`–`R12`, 30 subjects each = 360 subjects; 72 checks)** (`MASTER_SEED = 73182026`):
   - `R01_baseline_multi_bh`: Reference multi-breath-hold stack (`T=11..15`, `bpm=58..88`).
   - `R02_large_breathhold_pose`: Severe breath-hold translation (`1.7–2.5 mm`) and in-plane rotation (`0.026–0.040 rad`), constant + fundamental sinusoid.
   - `R03_large_clock_offset_mod`: Severe slice desynchronization (`|d| <= 0.074`, `|e| <= 0.054`).
   - `R04_sparse_temporal_lowT`: Minimum temporal sampling (`T=10..11`) with jittered nominal timestamps.
   - `R05_tachycardia_high_bpm`: High heart rate (`bpm=98..120`) with compressed diastole.
   - `R06_bradycardia_delayed_fill`: Low heart rate (`bpm=45..58`) with systematic delayed onset and delayed diastolic filling.
   - `R07_abrupt_slice_jumps`: High-rate unflagged single-frame whole-slice tracking jumps (`14%` frame probability, `6–12 mm`, shared by both chambers).
   - `R08_coherent_arc_outliers`: High-rate unflagged coherent short-arc contour shifts (`16%` contour probability, `3–4` contiguous angles, `5.5–11 mm`) + heavy-tailed `t_3.5` point noise.
   - `R09_strong_contour_radial`: Elevated independent per-contour radial expansion/contraction along field 0 (`sigma_c = 0.62–0.78 mm`).
   - `R10_heavy_shadow_dropout`: Severe persistent moving angular shadows (`3–4` adjacent angles) + `14%` whole-contour dropouts.
   - `R11_asymmetric_chamber_pathology`: Systematic single-chamber systolic deficit + asymmetric LV/RV dilation + dyssynchrony (tests biventricular clock/pose coupling and non-nominal code recovery).
   - `R12_heavy_tail_combined_stress`: Compound multi-nuisance stress (`sigma_pt = 0.60–0.70 mm` `t_3.5`, `sigma_c = 0.52–0.68 mm`, strong pose, clocks, jumps, arcs, shadows, and mixed pathology).
5. **`pooled_360_subject_sla`** (6 checks): Arithmetic mean across all 360 subjects against all 6 pooled contract ceilings.

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)
All control artifacts are stored privately under `authoring/bme-318-medicalimage-a-latent-ode-approach/b-controls/` and executed inside isolated Docker containers against the frozen `/tests/test.sh`:

| Control | Description | Reward | Checks (Pass/Total) | Failed Families | Key Pooled Metrics (Pos / Norm / Acc / Vol / Str / Time) |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `modules.py` (`NotImplementedError`) | **0.0** | 6 / 7 | 1 (`interface_determinism_and_antibypass`) | Aborted on first call (`NotImplementedError`) |
| `ctrl2_standalone_bypass` | Returns `(case["mean"], zeros(6,2))`, ignores observations | **0.0** | 12 / 92 | 14 (calib + all 12 regimes + pooled) | `0.736 / 1.607 / 0.0886 / 4.346 / 0.905 / 28.60` |
| `ctrl3_decoupled_no_clocks` | Huber-IRLS joint `Z` + 3D slice translation; ignores clocks & rotation | **0.0** | 12 / 92 | 14 (calib + all 12 regimes + pooled) | `0.454 / 0.737 / 0.0610 / 1.396 / 0.538 / 28.60` |
| `ctrl4_strong_huber_joint` | **Strong competent baseline**: full bug-free joint GN modeling all 48 `Z` + 10 zero-mean clocks `(d,e)` + 72 4-DOF breath-hold pose + MAP prior + standard Huber IRLS (no contour GLS, no hierarchical/redescending outlier rejection) | **0.0** | 81 / 92 | 4 (`R05`, `R07`, `R12`, `pooled_360_subject_sla`) | **`0.1819`** (fail) / `0.296` / **`0.0259`** (fail) / `0.696` / **`0.2280`** (fail) / **`10.03`** (fail) |
| `ctrl5_strong_no_clock_mod` | Full GLS + hierarchical slice-robust Cauchy + 4-DOF pose, omitting only sinusoidal clock modulation `e*sin(2pi t)` | **0.0** | 77 / 92 | 14 (calib + all 12 regimes + pooled) | `0.138 / 0.266 / 0.0217 / 0.642 / 0.167 /` **`14.83`** (fail) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, `92 / 92` checks passed, `0 / 360` hard physical violations.
  - Harbor verifier wall time: **`77.90 s`** (candidate runtime `68.65 s`, subprocess wall `69.58 s`) vs `verifier.timeout_sec = 600.0 s` -> **`7.70x`** timeout safety margin (`>= 4x` required).
  - Peak RSS: **`574.54 MiB`** (`<= 3072 MiB` budget).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, verifier wall time `7.02 s`.

### Oracle vs Strong Baseline vs Contract Limits & Headroom
| Metric | Contract Pooled | Oracle Pooled | Oracle Pooled Headroom | Strong Huber Baseline Pooled | Contract Regime | Oracle Worst Regime (Regime) | Oracle Regime Headroom | Strong Huber Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Position (mm) | `0.180` | `0.1136` | **36.9%** | `0.1819` (**FAIL**) | `0.221` | `0.1390` (`R12`) | **37.1%** | `0.2514` (**FAIL**) |
| Normal (deg) | `0.369` | `0.2425` | **34.3%** | `0.2960` | `0.438` | `0.2788` (`R12`) | **36.4%** | `0.3622` |
| Acceleration (mm/step²) | `0.0258` | `0.01800` | **30.2%** | `0.02589` (**FAIL**) | `0.0313` | `0.02129` (`R06`) | **32.0%** | `0.03214` (**FAIL**) |
| Volume (mL) | `0.814` | `0.5912` | **27.4%** | `0.6959` | `0.980` | `0.7596` (`R09`) | **22.5%** | `0.8765` |
| Strain (pp) | `0.214` | `0.1322` | **38.2%** | `0.2280` (**FAIL**) | `0.268` | `0.1669` (`R12`) | **37.7%** | `0.3383` (**FAIL**) |
| Timing (mbeat) | `9.30` | `5.37` | **42.3%** | `10.03` (**FAIL**) | `12.00` | `6.32` (`R12`) | **47.3%** | `12.60` (**FAIL**) |

Every continuous axis meets the `>= 15%` fair oracle headroom bar, with the binding axis (`R09_strong_contour_radial` Volume) at **`22.5%`** headroom (squarely in the `15%–24%` sweet spot). All 5 wrong controls fail `0.0`, including both strong competent baselines.

## 5. Verdict
**`ready_for_c`** — Independent blind hidden verifier, discrimination controls, and native Harbor 0.28.0 `oracle`/`nop` baselines all passed cleanly.
