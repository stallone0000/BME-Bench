# Role B Blind Independent Verifier Report — `bme-280-medicalphysi-quantification-of-hea` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Provenance Scan**: Verified `instruction.md`, `task.toml`, all files under `environment/**`, and all newly written verifier files under `tests/**` contain zero paper titles, authors, venues, DOIs, arXiv/GitHub links, local usernames, hostnames, internal paths, mirror URLs, symlinks, or archives. Only unmodified GPL-3.0 boilerplate URLs appear in `environment/LICENSE.txt`. All 10 task file SHA-256 digests match `PUBLIC-HANDOFF.md`.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user (required by Harbor), sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs offline on CPU (`cpus=2`, `memory_mb=4096`, `gpus=0`).
- **Real-BME-Systems Authenticity**: Confirmed authentic longitudinal adaptive radiotherapy contour tracking problem directly extending the upstream GPL-3.0 radiotherapy contour/slope pipeline (`helpers.py`, `get_slopes.py`, `pipeline.py`). Requires causal single-scan commits under coupled slice-dependent bending/twist setup motion (with correlated bony landmark mismatches), eccentric affinely z-tilted CBCT ring artifacts, yielding perforated thermoplastic mask contact, Gaussian PSF mixing, localized oscillatory streaks, missing FOV sectors, and multi-mechanism anatomical deformations (diffuse weight loss, focal nodal regression with PTV protrusion, transient radiation swelling, and smooth scan-specific sway).

## 2. Independent Verifier Architecture (`tasks/bme-280-medicalphysi-quantification-of-hea/tests/`)
Designed strictly from `CONTRACT.md` without inspecting `solution/` prior to full verifier creation:
- `test.sh`: Executable Harbor main-container entrypoint with `1090 s` outer watchdog, `trap cleanup EXIT`, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission on crash/timeout.
- `run_verifier.py`: Checks byte-exact starter prefix of `/workspace/helpers.py`, non-empty AST-valid suffix defining `recover(case)`, launches `isolated_worker.py` in a clean temp directory containing only clean starter snapshots (`starter_pipeline.py`, `starter_get_slopes.py`) and candidate `helpers.py` (`PYTHONPATH=tmp_dir`, excluding `/workspace`). Enforces `30 s` startup timeout, `25 s` per-scan timeout, `1080 s` suite timeout, and `<= 3072 MiB` peak worker RSS.
- `isolated_worker.py`: Sets every input array read-only (`setflags(write=False)`), verifies exact bytecode/signature integrity of all upstream functions in `helpers`, `pipeline`, and `get_slopes` before, during, and after execution, detects subprocess spawns via `RUSAGE_CHILDREN`, validates outputs via `pipeline.validate`, and reports peak RSS (`VmHWM`/`ru_maxrss`).
- `hidden_gen.py`: Deterministic (`SeedSequence(2026123101)`) blind generator producing **288 scored courses (1440 scans)** across **6 distinct clinical/physical regimes** (48 courses per regime: 16 each at horizons 5, 10, and 15) plus **4 boundary/edge courses + 1 exact determinism repeat (25 scans)** = **1465 scan calls** total:
  1. `shell_contact`: Tight nominal mask clearance (`0.75–2.05 mm`) with transient swelling and soft-tissue motion pushing skin into near/full contact with the yielding thermoplastic shell (`r_shell_in >= r_skin_scan`).
  2. `eccentric_rings`: Strong eccentric concentric rings (`2.5–4.0 mm` mid-slab offset, `1.05–1.65 mm` axial end shift, independent scan-to-scan jitter/jumps, 4 distinct resolvable frequencies in `[0.53, 1.88] rad/mm`, `260–305 HU` RMS).
  3. `focal_loss`: Sharp localized nodal/tumor regression lobes (`4.8–8.4 mm`, frequently exposing PTV protrusion `C(Y) < 0` on bilateral arcs `|cos θ| > 0.60`), coexisting with diffuse weight loss and scan-specific sway.
  4. `large_setup_motion`: Slice-dependent affine-z bending and twist near full CONTRACT bounds (`|dx0|, |dy0| <= 1.84 mm`, bend `1.15–1.84 mm`, `|phi0| <= 0.0605 rad`, `|dphi| <= 0.0258 rad`) plus 5–7 correlated bony landmark outliers (`2.8–6.0 mm` directional bias).
  5. `missing_and_scatter`: Two shifting missing FOV sectors + 2.5–5.0% scattered dropouts, elevated noise (`100–114 HU`), and localized oscillatory streaks.
  6. `combined_stress`: Simultaneous interaction of tight yielding shell contact, eccentric tilted rings (`240–290 HU`), focal regression with PTV protrusion, large setup motion with correlated anchor outliers, streaks, and missing FOV sectors.
  7. `edge_and_determinism`: Minimum grid `(16, 64)` with zero motion (`edge_0`), maximum grid `(22, 88)` at exact CONTRACT motion limits (`edge_1`), minimum grid with heavy missingness/streaks/contact (`edge_2`), maximum grid with extreme deformation (`edge_3`), and exact bit-for-bit replay of `edge_0` after intervening courses (`edge_4`).
- `hidden_metrics.py`: Independent float64 implementation of all 6 CONTRACT metrics (`Skin`, `Detail`, `Target`, `Mask`, `Area`, `Trend`) cross-checked to `< 1e-10` (observed `1.78e-15`) against clean upstream `starter_helpers.measure` and `starter_get_slopes.get_patient_slope_for_num_fx`.

### Blind Calibration Observation
During initial blind evaluation, sampling `plan` as a nearly circular neck (`rx ≈ ry`) created a `12 mm` un-sampled gap in radius `ρ` between inner tissue (`offset[-16..-10]`) and outer air (`offset[+10..+16]`), causing unweighted periodogram sidelobe beating in `correct()`. Modeling realistic head-and-neck slab anatomy (mid-neck waist, inferior lateral trapezius flare, superior AP mandible/occiput elongation) and ensuring distinct resolvable ring frequencies (`Δf >= 0.25 rad/mm`, above the `2π/33 = 0.19 rad/mm` Rayleigh limit) resolved this unphysical gap while preserving strict adherence to `CONTRACT.md`.

## 3. Discrimination Control Matrix (`authoring/.../b-controls/`)
All 6 controls were executed through `/tests/test.sh` inside `bmebench-b-bme-280-medicalphysi-quantification-of-hea:verify` (`--cpus=2`):

| Control | Description | Checks Passed | Reward | Primary Failure Mode |
|---|---|---:|---:|---|
| `control1_nop` | Untouched starter workspace | 0 / 1 | `0.0` | Empty suffix rejected at integrity gate |
| `control2a_standalone_bypass` | Sidecar module in `/workspace/` imported by suffix | 1 / 2 | `0.0` | Isolated temp dir raises `ModuleNotFoundError` |
| `control2b_monkeypatch_bypass` | Valid prefix; monkey-patches `helpers.measure` | 1 / 2 | `0.0` | Pre-run bytecode check raises `RuntimeError` |
| `control3_decoupled_naive` | Global median shift + fixed-mask box threshold + smooth | 8 / 50 | `0.0` | Fails all 6 regimes × all 6 axes + all 6 pooled axes (42/42 metrics failed) |
| `control4_strong_competent_baseline` | Full 6-DOF RANSAC+IRLS affine-z pose + 2D mid-slab eccentric ring fit (no axial tilt) + Gaussian PSF at nominal mask (no contact yielding) + exact inverse polygon + EWMA | 28 / 50 | `0.0` | Passes all 8 interface/edge/determinism/budget checks; **fails all 6 regimes** and **4 pooled axes** (`skin=0.3641`, `detail=0.0617`, `target=0.2710`, `mask=0.1721`; 22/42 metrics failed) |
| `control5_r0_winner` | Archived Round 0 winning strategy (`a-controls/r0_winner`) | 8 / 50 | `0.0` | Passes all 8 interface/edge/determinism/budget checks; **fails all 6 regimes × all 6 axes + all 6 pooled axes** (`skin=1.2648`, `detail=0.2108`, `target=0.8876`, `mask=0.6937`, `area=0.4293`, `trend=0.4341`; 42/42 metrics failed) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **`oracle`**: `reward.txt = 1.0`, `50 / 50` hidden checks passed, `0` Harbor exceptions, verifier elapsed **`109.23 s`** (`verifier.timeout_sec = 1140.0 s` = **`10.44x`** verify time, well above `>= 4x`), max per-scan latency **`1.4306 s`** (`<= 25 s`), peak worker RSS **`200.52 MiB`** (`<= 3072 MiB`), `1465` scan calls, determinism `max_abs_diff = 0.0`.
- **`nop`**: `reward.txt = 0.0`, `0 / 1` checks passed, `0` Harbor exceptions, total job time `25 s`.

### Oracle vs Strong Competent Baseline vs Round 0 Winner vs Limits

| Axis | Pooled Limit | Oracle Pooled (Headroom) | Strong Baseline Pooled | R0 Winner Pooled | Regime Limit | Oracle Worst Regime (Headroom) | Strong Baseline Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skin (mm) | `0.286` | `0.21433` (`+25.06%`) | `0.3641` (**FAIL**) | `1.2648` (**FAIL**) | `0.308` | `0.25683` (`+16.61%`, `shell_contact`) | `0.4411` (**FAIL**) |
| Detail (mm) | `0.0498` | `0.03793` (`+23.84%`) | `0.0617` (**FAIL**) | `0.2108` (**FAIL**) | `0.0535` | `0.03994` (`+25.35%`, `combined_stress`) | `0.0723` (**FAIL**) |
| Target (mm) | `0.234` | `0.17040` (`+27.18%`) | `0.2710` (**FAIL**) | `0.8876` (**FAIL**) | `0.258` | `0.19830` (`+23.14%`, `combined_stress`) | `0.3290` (**FAIL**) |
| Mask (mm) | `0.150` | `0.09144` (`+39.04%`) | `0.1721` (**FAIL**) | `0.6937` (**FAIL**) | `0.162` | `0.10582` (`+34.68%`, `focal_loss`) | `0.2031` (**FAIL**) |
| Area (pp) | `0.172` | `0.08809` (`+48.78%`) | `0.1310` | `0.4293` (**FAIL**) | `0.200` | `0.10988` (`+45.06%`, `combined_stress`) | `0.1646` |
| Trend (pp) | `0.174` | `0.09170` (`+47.30%`) | `0.1404` | `0.4341` (**FAIL**) | `0.211` | `0.12022` (`+43.03%`, `shell_contact`) | `0.1771` |

## 5. Verdict
All blind verification, anti-bypass, determinism, resource budget, wrong-control discrimination (including strong competent baseline and Round 0 winner rejection), and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` checks succeeded cleanly. Temporary verification Docker image `bmebench-b-bme-280-medicalphysi-quantification-of-hea:verify` has been removed and zero orphan containers remain. Task status: **`ready_for_c`**.
