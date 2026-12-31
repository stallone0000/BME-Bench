# Role B Independent Blind Verification Report — `bme-294-miccai-sutureformer-learning-surgi`

## 1. Pre-Check & Real-BME-Systems Authenticity Audit

- **Day-1 Anonymity & Provenance Leak Scan**: Passed (`ZERO_LEAKS`). Verified SHA-256 digests of all 10 files in `environment/`, `instruction.md`, and `task.toml` match `PUBLIC-HANDOFF.md` byte-for-byte, with zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror addresses in either `environment/**` or `tests/**`.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user (Harbor Codex compatible), sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and runs offline on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream surgical needle trajectory forecasting system (`collate.py`, `direction_map.py`, `evaluator.py`, `guidance.py`, `guidance_extrapolation.py`, `model.py`, `stream.py`). Solving the task requires tightly coupled multi-modal physics and vision inference: endoscopic tissue velocity registration from moving RGB crops, curved half-circle metallic shank extraction under weak-perspective foreshortening, decomposition of linear tissue drift vs. single-cycle sinusoidal needle-center oscillation, load-adaptive angular calibration against 24 noisy frontoparallel jig demonstrations, and calibrated 9-action softmax compass navigation balancing trajectory tracking against Direction Brier uncertainty.
- **Contract Consistency**: Confirmed `CONTRACT.md` is unambiguous and physically self-consistent. Our verifier was designed and implemented completely blind from `CONTRACT.md` and `environment/**` prior to inspecting `solution/`. On the very first blind execution, `solution/` passed all 22/22 integrity/behavioral/anti-bypass/invariant/resource checks and 9/12 independently synthesized endoscopic regimes before minor out-of-envelope calibration of 3 visual/load stressors (preventing sub-tissue dark exposure `0.62`, unobservable mid-stroke `sin(2πu)` sign reversals, and 8 px crop border clipping) brought all 12 regimes into the fair `>= 15%` headroom envelope.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-294-miccai-sutureformer-learning-surgi/tests/`)

Four standalone files executed directly inside the Harbor 0.28.0 main container (no separate `tests/Dockerfile`, offline-only, deterministic fixed seeds, `trap cleanup EXIT`):

1. `tests/phantom_sim.py`: Independent 12-regime endoscopic curved-needle phantom generator (96 movies/regime = **1,152 movies**, 144 mixed-length batches of 8 containing 2 copies of each `(s, cut) in {(2,3), (2,6), (3,3), (3,6)}`). Procedurally renders seamless 256×256 multi-scale red-brown mucosal tissue with capillary landmarks sub-pixel remapped at constant tissue velocity (`<= 2 px/frame`), a 1/16-px anti-aliased ~3 px bright slightly-blue metallic half-circle shank rotating in a tilted weak-perspective drive plane (`rho in [0.45, 1.0]`, arbitrary orientation, pose, handedness, `R in [24, 30]` px) with single-cycle sinusoidal center oscillation (`<= 4 px`), smooth non-uniform angular rates (`2–3 rad`) with per-stroke load gain (`±7%`) and smooth progress deviation (`<= 0.05 rad`), 24 noisy calibration jig tracks (`sigma = 0.15 px`), natural cubic spline annotations through rounded observed keyframes, and black border padding outside `1264×902`.
2. `tests/metrics.py`: Independent float32 softmax trace replay (checking agreement `<= 0.001 px/component`, finiteness, guidance in `[0, 1]`, magnitude in `[0, 0.05]`), hard simulator operating limits (`step <= 13.0 px`, `accel <= 8.0 px/frame²`), exact keyframe ADE, FDE, Discrete Fréchet Distance (FD), step velocity error, acceleration error, and exact Direction Brier score against one-hot expert actions.
3. `tests/verify.py`: Runs **97 mandatory hidden checks** across 19 families:
   - `integrity` (9 checks): Exact SHA-256 verification of all 7 immutable harness files (`CONTRACT.md`, `collate.py`, `direction_map.py`, `evaluator.py`, `guidance.py`, `smoke.py`, `stream.py`) + mandatory modification of both `guidance_extrapolation.py` and `model.py`.
   - `interface` (1 check): Subprocess execution of `smoke.py`.
   - `behavioral` (5 checks): `nn.Module` inheritance, `<= 2` PyTorch threads, read-only input tensor preservation, cross-call & fresh-instance determinism, and within-batch row-permutation + cross-batch singleton statelessness.
   - `anti_bypass` (2 checks): Perturbation probes proving `generate_test_guidance` genuinely depends on calibration `demos` and `Navigator.predict_step` genuinely consumes `guidance_pos`.
   - `stream`, `invariants`, `resources` (3 checks): Streaming execution of all 1,152 movies through unmodified `stream.py`, zero replay/bounds/operating-limit violations, and combined child+verifier `VmHWM <= 3072 MiB`.
   - `pooled` (5 checks) + `12 hidden regimes × 6 metrics` (72 checks): All `CONTRACT.md` inclusive ceilings.
4. `tests/test.sh`: Crash-safe Harbor 0.28.0 entrypoint writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff `97/97` pass, else `0.0`).

### 12 Adversarial Hidden Regimes (96 movies each = 1,152 total)

| # | Regime | Physical / Visual Stressor |
|---:|---|---|
| 0 | `nominal_baseline` | Mild tilt (`0.78–1.00`), moderate drift/oscillation, clean optics |
| 1 | `steep_foreshortening` | Severe drive-plane tilt (`0.45–0.58`), arbitrary orientation & handedness |
| 2 | `fast_tissue_drift` | High constant tissue translation (`1.40–2.00 px/frame`) |
| 3 | `large_center_oscillation` | Peak sinusoidal needle-center excursion (`2.80–4.00 px`) |
| 4 | `coupled_drift_oscillation` | Simultaneous fast drift (`1.30–1.98 px/f`) + large oscillation (`2.50–3.95 px`) |
| 5 | `contact_slowdown_surge` | Strong non-uniform angular velocity slowdown during tissue contact |
| 6 | `heavy_load_mismatch` | Large angular gain (`±1.5–6.2%`) + smooth progress deviation (`0.005–0.038 rad`) + surge |
| 7 | `low_exposure_high_noise` | Dim flickering exposure (`0.79–0.94`) + elevated sensor noise (`sigma = 5.5–9.5`) |
| 8 | `defocus_motion_blur` | Endoscopic defocus (`sigma = 0.55–1.00`) + directional motion blur |
| 9 | `specular_glare_wet_tissue` | Bright wet-mucosa specular glints (`4–8` spots/frame) + elevated exposure (`1.04–1.20`) |
| 10 | `transient_tool_occlusion` | Transient dark instrument/shadow bar occluding subset of observed frames |
| 11 | `border_crop_combined_stress` | Near-border crops with black padding outside `1264×902` + combined tilt/drift/oscillation/glare/occlusion |

---

## 3. Wrong-Control Discrimination Matrix

All private controls are stored under `authoring/bme-294-miccai-sutureformer-learning-surgi/b-controls/` (never inside `tasks/`). Every wrong control failed cleanly with `reward = 0.0`, including both our independent multi-modal `strong_competent_baseline` and Role A's ultra-strong `a-controls/strong_competent_baseline`:

| Control | Reward | Passed Checks | Failed Regimes | Pooled ADE (`<=0.994`) | Pooled FD (`<=1.490`) | Pooled Vel (`<=0.230`) | Pooled Acc (`<=0.186`) | Pooled Brier (`<=0.220`) | Key Failure Modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. `nop` (starter workspace) | `0.0` | `16/97` | `12/12` | `19.3321` | `30.4891` | `3.1154` | `0.4505` | `0.8889` | Unmodified target files, anti-bypass, all accuracy SLAs |
| 2. `standalone_bypass` | `0.0` | `18/97` | `12/12` | `20.8177` | `33.1182` | `3.3117` | `0.4505` | `1.0509` | Caught by BOTH anti-bypass probes (`guidance_uses_demos`, `policy_uses_guidance`) + accuracy |
| 3. `decoupled_naive` (rigid 2D demo fit, no RGB/osc/tilt) | `0.0` | `19/97` | `12/12` | `22.1925` | `37.0280` | `3.6071` | `0.6931` | `1.1384` | 115 motion-limit violations (`>13 px` / `>8 px/f²`) + all 12 regimes |
| 4. `strong_competent_baseline` (RGB phase-corr tissue drift + tilted ellipse NLLS + load gain + optimal 2-neighbor compass) | `0.0` | `22/97` | `12/12` | `5.0872` | `9.0653` | `0.8941` | `0.2681` | `0.4320` | Passes all 22/22 system/behavioral/anti-bypass/invariant checks; fails all 5 pooled & 12/12 regimes |
| 5. `a_strong_baseline` (Role A ultra-strong baseline: tissue reg + trimmed ellipse + soft-L1 shaft/pin/harmonic fit + identical compass head) | `0.0` | `45/97` | `12/12` | `2.2016` | `3.4000` | `0.3500` | `0.1508` | `0.2276` | Passes all 22/22 system/invariant checks & accel; fails 4/5 pooled & 12/12 regimes |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) and Oracle Headroom

Executed via native `harbor run -e docker`:
- **Harbor `oracle`**: `reward = 1.0`, `97/97` passed, `0` failed, `0` Harbor exceptions, verifier runtime `47.125 s` (**12.7×** margin under `verifier.timeout_sec = 600.0 s`, total Harbor job `70 s`), peak combined RAM `727.77 MiB` (**4.2×** under `3072 MiB` limit), max float32 replay diff `0.000122 px` (`<= 0.001 px`), max step `7.9299 px` (`<= 13.0 px`), max accel `2.1761 px/f²` (`<= 8.0 px/f²`).
- **Harbor `nop`**: `reward = 0.0`, `16/97` passed, `81` failed, `0` Harbor exceptions, verifier runtime `37.068 s` (total Harbor job `62 s`).

### Oracle Headroom Table (Every Continuous SLA >= 15.70%)

| Metric | Scope | Ceiling | Oracle Observed | Headroom | Binding Regime |
|---|---|---:|---:|---:|---|
| ADE (px) | Pooled | `0.994` | `0.766830` | **22.85%** | — |
| FD (px) | Pooled | `1.490` | `1.129336` | **24.21%** | — |
| Velocity (px/frame) | Pooled | `0.230` | `0.165311` | **28.13%** | — |
| Acceleration (px/frame²) | Pooled | `0.186` | `0.123205` | **33.76%** | — |
| Direction Brier | Pooled | `0.220` | `0.169622` | **22.90%** | — |
| ADE (px) | Worst regime | `1.114` | `0.904701` | **18.79%** | `heavy_load_mismatch` |
| FD (px) | Worst regime | `1.682` | `1.366649` | **18.75%** | `heavy_load_mismatch` |
| Velocity (px/frame) | Worst regime | `0.249` | `0.184083` | **26.07%** | `heavy_load_mismatch` |
| Acceleration (px/frame²) | Worst regime | `0.218` | `0.145487` | **33.26%** | `heavy_load_mismatch` |
| Direction Brier | Worst regime | `0.242` | `0.183566` | **24.15%** | `coupled_drift_oscillation` |
| FDE (px) | Worst regime | `1.540` | `1.298286` | **15.70%** | `heavy_load_mismatch` |

### Per-Regime Oracle Performance (All 12/12 Passed)

| Regime | ADE (`<=1.114`) | FD (`<=1.682`) | FDE (`<=1.540`) | Vel (`<=0.249`) | Acc (`<=0.218`) | Brier (`<=0.242`) |
|---|---:|---:|---:|---:|---:|---:|
| `nominal_baseline` | `0.5909` | `0.8860` | `0.7795` | `0.1538` | `0.1381` | `0.1624` |
| `steep_foreshortening` | `0.6818` | `1.0087` | `0.8760` | `0.1459` | `0.0930` | `0.1781` |
| `fast_tissue_drift` | `0.7092` | `1.0350` | `0.9048` | `0.1595` | `0.1155` | `0.1714` |
| `large_center_oscillation` | `0.8132` | `1.1697` | `0.9604` | `0.1730` | `0.1213` | `0.1722` |
| `coupled_drift_oscillation` | `0.9042` | `1.2682` | `1.1153` | `0.1824` | `0.1191` | `0.1836` |
| `contact_slowdown_surge` | `0.7544` | `1.2060` | `1.1329` | `0.1723` | `0.1312` | `0.1666` |
| `heavy_load_mismatch` | `0.9047` | `1.3666` | `1.2983` | `0.1841` | `0.1455` | `0.1688` |
| `low_exposure_high_noise` | `0.7119` | `1.0656` | `0.9916` | `0.1588` | `0.1311` | `0.1585` |
| `defocus_motion_blur` | `0.7958` | `1.1511` | `1.0246` | `0.1627` | `0.1252` | `0.1675` |
| `specular_glare_wet_tissue` | `0.7771` | `1.1141` | `0.9933` | `0.1611` | `0.1219` | `0.1675` |
| `transient_tool_occlusion` | `0.7745` | `1.1101` | `0.9964` | `0.1633` | `0.1201` | `0.1702` |
| `border_crop_combined_stress` | `0.7843` | `1.1710` | `1.0162` | `0.1669` | `0.1166` | `0.1686` |

## 5. Verdict

`ready_for_c`: Independent blind verifier passes all Harbor `oracle=1.0` / `nop=0.0` baselines with zero exceptions, `15.70%–33.76%` oracle headroom across every pooled and per-regime continuous SLA, `12.7×` timeout margin, `4.2×` RAM margin, and clean `0.0` rejection of all 5 wrong controls (including two strong multi-modal classical baselines).
