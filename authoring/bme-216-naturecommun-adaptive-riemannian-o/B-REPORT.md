# Role B Blind Independent Grader Report — `bme-216-naturecommun-adaptive-riemannian-o` (Round 2)

## 1. Pre-Check & Authenticity Audit (Blind Phase)
- **Public Digest Verification**: All 9 public files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/docker-compose.yaml`, `environment/registration.py`, `environment/sensor.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across all public files.
- **Container & GPU Compliance**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64` with default root user preserved and CPU thread limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`). `environment/docker-compose.yaml` reserves 1 NVIDIA GPU.
- **Real-BME-Systems Authenticity**: Confirmed genuine 3D two-color expansion/fluorescence microscopy GPU registration & scanner calibration benchmark anchored to the upstream `LiteLNCCLoss` multi-scale 3D local normalized cross-correlation kernel (`registration.py` + `sensor.py`).
- **Contract Consistency**: `CONTRACT.md` specifies exact coordinate conventions, scanner affine model $R(c,q,b)$, progressive tracer stream prefixes ($8D, 12D, 16D$), hard diffeomorphic & numerical bounds, exact float64 metric formulas ($A, B, C, D, E, F$), and all 42 inclusive acceptance ceilings across 7 scopes (Pooled + 6 overlapping acquisition regimes). Zero ambiguities or contradictions found.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **`tests/test.sh`**: Main-container Harbor 0.28.0 verifier entrypoint (`chmod +x`), enforces 2-thread CPU caps, creates `/logs/verifier`, cleans temporary directories via `trap cleanup EXIT`, invokes `/tests/hidden_grader.py` under a 540 s timeout within the 600 s verifier budget, guarantees clean `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`) on crashes/timeouts, and operates 100% offline.
- **`tests/hidden_grader.py`**: Self-contained blind verifier embedding immutable host reference copies of `sensor.py` (`_RefBox`, `ref_fused_lncc_loss`, `ref_lattice`, `ref_observe`, `ref_pyramid`, `ref_rectify_scan`) and `RefLiteLNCCLoss` plus an independent analytic GPU 3D microscopy & scanner physics generator.
- **10 Distinct Verification Families (114 total mandatory checks)**:
  1. `integrity_and_anti_bypass` (6 checks): exact SHA-256 of `sensor.py`, exact prefix SHA-256 of `registration.py` up to `    # Editable extension`, AST & runtime non-override verification of all 6 fixed `LiteLNCCLoss` methods, anti-monkeypatch check on `F.grid_sample`/`F.avg_pool3d`/`sensor.fused_lncc_loss`, fixed loss (`< 1e-6`) & prediction gradient (`< 1e-5`) agreement across scales `(4, 2, 1)`, no unauthorized hooks, and strictly positive CUDA event duration around candidate methods.
  2. `identical_frame_boundary` (1 check): zero-track (`[2, 0, 6]`), zero-drift identical-frame full 3-scale run enforcing all hard checks and `max(|u|, |v|) <= 0.15` voxels.
  3. `block_expansion` (12 scored pairs): localized smooth swelling/contraction pockets, low slip, mild attenuation, high bead precision.
  4. `block_chromatic` (12 scored pairs): differential chromatic drift/gain/skew and strong spatial staining attenuation + gamma/background mismatch, low slip, strong attenuation, high bead precision.
  5. `block_axial` (12 scored pairs): large axial pitch (`0.40–0.48 µm`), stronger axial tissue motion, sharp per-channel stage jumps and gain resets, high slip, mild attenuation, high bead precision.
  6. `block_blur` (12 scored pairs): anisotropic optical PSF mismatch between fixed/moving frames and lower bead localization precision (`0.095–0.195` voxels), low slip, mild attenuation, low precision.
  7. `block_combined` (12 scored pairs): simultaneous high slip, strong attenuation, low precision, optical blur mismatch, axial motion, and swelling pockets.
  8. `reverse_order_determinism` (2 checks): fresh-instance reverse-order replay of two scored pairs (`Combined_05` then `Expansion_02`) matching forward outputs (`u`, `v`, `a_4`, `a_2`, `a_1`, `confidence`) within `1e-5`.
  9. `regime_and_pooled_slas` (42 checks): all 7 scopes (Pooled, Low slip, High slip, Strong attenuation, Mild attenuation, High precision, Low precision) × 6 float64 metrics (`A, B, C, D, E, F`) against exact `CONTRACT.md` ceilings.
  10. `resource_and_runtime_budget` (3 checks): wall time `<= 480 s`, peak RSS `<= 3 GiB`, peak PyTorch CUDA allocation `<= 2 GiB`.
- Every scored pair spans native dimensions `(D, H, W) in [21..57]` (`1 mod 4`), enforces read-only input integrity, plain `cuda:0` `float32` finiteness, calibration bounds (`|b0| <= 4`, `|b1,b2| <= 2.5`), outer-face clamping (`<= 1e-5`), per-step norm (`<= 0.65001`), confidence bounds (`[0, 1]`), and float64 8-corner elementary-cell discrete Jacobian determinants in `[0.05, 6.0]` on both final maps `u` and `v`. Every pair also includes shared broad boundary-clamped matrix slip `h(p)`, lateral coverage gaps across depth bands, locally contaminated depth bands (`76%` contamination), and mixed contamination subtypes (large mismatches, coherent false associations, and fraction-of-a-voxel unresolved neighbors).

## 3. Wrong-Control Discrimination Matrix (Private Controls in `b-controls/r2/`)
All 5 independent wrong controls (including the elite classical baseline and the reconstructed archived Round 1 `gpt-6.2-sol medium` winning strategy) were evaluated in isolated `--rm --cpus=2` GPU containers against the frozen `tests/` suite:

| Control | Description | Reward | Pass / Total | SLA Fails | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `registration.py` | **0.0** | 79 / 114 | 35 / 42 | Fails `A, B, C, D, F` across all 7 scopes (`A=0.1300`, `B=0.3848`, `C=0.2500`, `D=0.1026`, `F=0.1841`) |
| `ctrl2_bypass` | Standalone bypass overriding `forward()` | **0.0** | 5 / 10 | — | Blocked immediately by `integrity_and_anti_bypass` (AST, runtime method check, fixed loss/grad mismatch, 0 ms CUDA) |
| `ctrl3_decoupled_naive` | Per-slice OLS affine + smoothed LNCC GD + 1-step inverse + threshold confidence | **0.0** | 9 / 72 | — | Fails `identical_frame_boundary` and all 60/60 hard discrete Jacobian checks (`det(J)` foldings in `[-88, 181]`) |
| `ctrl4_strong_competent` | Bug-free classical expert solver: 5×5×5 Dirichlet sine + Huber-IRLS L2-smoothed affine + Adam Dirichlet-heat LNCC + 24-step damped fixed-point inverse + MAD-scaled mixture confidence | **0.0** | 86 / 114 | **28 / 42** | Passes all 60 hard checks, integrity, identical-frame, replay & resources, yet fails ALL 7 scopes on **4 competing axes**: `A=0.02736` (`-27.9%`), `B=0.06267` (`-37.0%`), `D=0.02790` (`-39.8%`), `E=0.15466` (`-27.3%`) due to un-decoupled matrix slip `h`, non-edge-preserving jump smoothing, and lack of symmetric pullback inverse |
| `ctrl5_r1_winner` | Archived Round 1 `gpt-6.2-sol medium` winning strategy (`registration.py` + `registration_math.py`) | **0.0** | 72 / 114 | **42 / 42** | Passes all hard/integrity/replay checks, fails **42/42** SLAs across all 6 metrics (`A=0.08702`, `B=0.15190`, `C=0.25000`, `D=0.05678`, `E=0.13691`, `F=0.07065`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `0` Harbor exceptions, `114 / 114` checks passed, `wall_sec = 71.03 s` (`verifier.timeout_sec = 600.0 s` = **8.45×** oracle verify time), `aggregate_cuda_ms = 16072.0 ms`, `peak_rss = 1.81 GiB` (`<= 3.0 GiB`), `peak_cuda = 0.19 GiB` (`<= 2.0 GiB`).
- **`nop`**: `reward = 0.0`, `0` Harbor exceptions, `79 / 114` checks passed (`35 / 42` SLAs failed), `wall_sec = 16.15 s`.

### Oracle 42-SLA Headroom Table (Harbor Official Run — All 42/42 `>= 15.25%` Headroom)

| Scope | A (µm) / Ceil (HR) | B (µm) / Ceil (HR) | C / Ceil (HR) | D / Ceil (HR) | E / Ceil (HR) | F (µm) / Ceil (HR) |
|---|---|---|---|---|---|---|
| **Pooled** | 0.017432 / 0.021394 (**+18.5%**) | 0.032305 / 0.045753 (**+29.4%**) | 0.086269 / 0.113172 (**+23.8%**) | 0.016552 / 0.019967 (**+17.1%**) | 0.099430 / 0.121514 (**+18.2%**) | 0.017920 / 0.024771 (**+27.7%**) |
| **Low slip** | 0.016391 / 0.020840 (**+21.4%**) | 0.029504 / 0.043518 (**+32.2%**) | 0.082505 / 0.106228 (**+22.3%**) | 0.016127 / 0.019553 (**+17.5%**) | 0.097709 / 0.120400 (**+18.9%**) | 0.015693 / 0.023713 (**+33.8%**) |
| **High slip** | 0.018994 / 0.022549 (**+15.8%**) | 0.036507 / 0.050500 (**+27.7%**) | 0.091915 / 0.128038 (**+28.2%**) | 0.017188 / 0.021393 (**+19.6%**) | 0.102011 / 0.125628 (**+18.8%**) | 0.021261 / 0.027236 (**+21.9%**) |
| **Strong attenuation** | 0.019266 / 0.023737 (**+18.8%**) | 0.035555 / 0.051633 (**+31.1%**) | 0.082077 / 0.129740 (**+36.7%**) | 0.017684 / 0.021879 (**+19.2%**) | 0.099977 / 0.119431 (**+16.3%**) | 0.019199 / 0.027337 (**+29.8%**) |
| **Mild attenuation** | 0.016210 / 0.020215 (**+19.8%**) | 0.030138 / 0.042623 (**+29.3%**) | 0.089064 / 0.105093 (**+15.2%**) | 0.015797 / 0.019230 (**+17.9%**) | 0.099065 / 0.126174 (**+21.5%**) | 0.017068 / 0.023309 (**+26.8%**) |
| **High precision** | 0.015579 / 0.019899 (**+21.7%**) | 0.029606 / 0.041221 (**+28.2%**) | 0.080495 / 0.101780 (**+20.9%**) | 0.015681 / 0.019139 (**+18.1%**) | 0.101300 / 0.126707 (**+20.1%**) | 0.015407 / 0.022244 (**+30.7%**) |
| **Low precision** | 0.020212 / 0.024362 (**+17.0%**) | 0.036354 / 0.054156 (**+32.9%**) | 0.094930 / 0.134709 (**+29.5%**) | 0.017858 / 0.022015 (**+18.9%**) | 0.096624 / 0.118631 (**+18.6%**) | 0.021691 / 0.029043 (**+25.3%**) |

### Block Means (Oracle vs `ctrl4_strong_competent` vs `ctrl5_r1_winner`)
- **Expansion**: Oracle `A=0.013751, B=0.025358, C=0.079355, D=0.014304, E=0.101165, F=0.012636`
- **Chromatic**: Oracle `A=0.016765, B=0.030778, C=0.071227, D=0.016864, E=0.099333, F=0.014730`
- **Axial**: Oracle `A=0.016221, B=0.032680, C=0.090903, D=0.015874, E=0.103401, F=0.018854`
- **Blur**: Oracle `A=0.018657, B=0.032374, C=0.096933, D=0.017213, E=0.092627, F=0.019713`
- **Combined**: Oracle `A=0.021767, B=0.040333, C=0.092926, D=0.018503, E=0.100621, F=0.023668`

## 5. Verdict
`ready_for_c` — All blind independence, anonymity, authenticity, discrimination (`5/5` wrong controls failed including strong classical baseline and Round 1 winner), headroom (`42/42` SLAs `>= 15.25%`), Docker hygiene, and native Harbor 0.28.0 double-baseline gates (`oracle=1.0`, `nop=0.0`, `0` exceptions) are satisfied.
