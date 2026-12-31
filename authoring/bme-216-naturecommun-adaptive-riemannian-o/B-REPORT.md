# Role B Independent Blind Verification Report (Round 1)

**Task ID**: `bme-216-naturecommun-adaptive-riemannian-o`  
**Theme / Stack**: `T03_MIC` / `imaging-gpu`  
**Verifier Architecture**: Harbor 0.28.0 main-container verifier (`tests/test.sh` + `tests/hidden_grader.py`)  
**Blind Independence**: Designed, calibrated, and frozen strictly from public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or Role A's internal reports prior to freezing `tasks/.../tests/`.

---

## 1. Pre-Check Summary (Anonymity, Authenticity, Contract)

- **Public Manifest Integrity**: All 9 files in `PUBLIC-HANDOFF.md` match their declared SHA-256 digests identically.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper titles, authors, venues, DOIs, arXiv IDs, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and leaves default `root` user intact; `docker-compose.yaml` reserves 1 NVIDIA GPU.
- **Real-BME-Systems Authenticity**: Verified authentic GPU 3D multi-resolution deformable fluorescence microscopy registration built directly on upstream `LiteLNCCLoss` (`registration.py`) and `sensor.py`, coupling:
  1. Multi-level slice-wise detector offset rectification (`rectify`, `[2, D, 2]` native voxels across `s = 4, 2, 1`) from corrupted sparse bead tracks (`N = 16D` per channel with depth/channel-varying localization noise, random outliers, coherent false-association clusters, and dim-region outlier bursts), separating smooth boundary-clamped 3D tissue motion from common stage wander, chromatic runout, jitter, and abrupt channel-specific depth slips;
  2. Multi-resolution LNCC-driven 3D diffeomorphic tissue deformation (`advance` across `[(4,14,3), (2,16,5), (1,22,5)]`, `smooth_dr = 0.0006`) under step norm (`<= 0.65001`), outer-face clamping (`<= 1e-5`), anisotropic physical pitches, uneven staining/attenuation, and mismatched optical PSF blur;
  3. High-accuracy two-way diffeomorphic inversion (`inverse`) satisfying discrete 8-corner Jacobian volume ratios in `[0.05, 6.0]` on both maps and sub-nanometer-scale two-way round-trip consistency (`E <= 0.001594 µm`).

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

The frozen verifier (`test.sh` + `hidden_grader.py`) executes freshly inside the Harbor `main` container with `timeout 540`, `trap cleanup EXIT`, independent in-verifier implementations of `fused_lncc_loss`, `observe`, `pyramid`, and `rectify_scan`, and evaluates **107 hidden checks across 9 structured families**:

1. **`integrity_and_anti_bypass` (5 cases)**:
   - Exact SHA-256 verification of `/workspace/registration.py` prefix up through `    # Editable extension` inclusive (`3521` bytes, `c71bce64...`).
   - Exact SHA-256 verification of `/workspace/sensor.py` (`d0e8a810...`).
   - Import and fixed-method integrity check confirming `__init__`, `set_scales`, `set_iterations`, `set_current_scale_and_iterations`, `get_image_padding`, and `forward` are unmodified on `LiteLNCCLoss`.
   - Dynamic sensor equivalence check verifying candidate `forward` loss (`abs < 1e-6`) and prediction gradient (`max abs < 1e-5`) against the independent sensor reference formula across `kernel_size = 3, 5`.
   - Positive aggregate CUDA event duration around submitted methods (`> 0 ms`).
2. **`block1` (12 pairs — Local Expansion)**: Low slip, mild attenuation, high bead precision; emphasizes localized smooth gel swelling/expansion pockets (`det J` variation).
3. **`block2` (12 pairs — Chromatic Drift & Uneven Staining)**: Low slip, strong attenuation, high bead precision; emphasizes divergent channel 0/1 chromatic runout, depth/regional staining dim pockets, higher dim-zone readout noise, and concentrated outlier bursts.
4. **`block3` (12 pairs — Axial Anisotropy & Slip)**: High slip, mild attenuation, high bead precision; emphasizes high axial pitch anisotropy (`sz in [0.41, 0.48] µm`, `sx, sy in [0.14, 0.165] µm`), stronger axial tissue motion `t_z`, and 1–2 abrupt depth slips (`0.85–1.65` vox) at distinct depths per channel.
5. **`block4` (12 pairs — Mismatched Optical Blur)**: Low slip, mild attenuation, lower bead precision; emphasizes mismatched anisotropic optical PSF blur across frames and channels plus elevated bead localization noise.
6. **`block5` (12 pairs — Combined Stress)**: High slip, strong attenuation, lower bead precision; combines local expansion, chromatic runout, multi-channel abrupt slips, strong attenuation/dim pockets, mismatched PSF blur, and coherent false-association bead bursts.
   - Grid shapes across the 60 pairs span native lengths `21–57` (`1 mod 4`), including explicit boundary sizes `21` and `57`, and native pitches `sx, sy in [0.14, 0.20]`, `sz in [0.28, 0.48]`.
7. **`hard_invariants_and_diffeomorphism` (1 aggregate case over all 60 pairs)**:
   - Plain finite `float32` `torch.Tensor` on `cuda:0` with exact shape on every call;
   - `|offset| <= 4.0`, outer-face `|w| <= 1e-5` on every `advance` and `inverse`, `||u_{k+1} - u_k||_2 <= 0.65001` on every `advance`;
   - Discrete 8-corner elementary-cell volume ratios in `[0.05, 6.0]` on BOTH final forward (`u`) and reverse (`v`) maps.
8. **`regime_and_pooled_slas` (36 cases)**: All 6 metrics (`A, B, C, D, E, F`, computed in `float64` per `CONTRACT.md`) across `Pooled` (`1..5`), `Low slip` (`1,2,4`), `High slip` (`3,5`), `Strong attenuation` (`2,5`), `Mild attenuation` (`1,3,4`), and `High precision` (`1,2,3`).
9. **`boundary_stability_determinism_and_resources` (5 cases)**:
   - Identical-frame zero-drift pair with `N = 0` tracks: passes all hard checks with `max|u| <= 0.15` and `max|v| <= 0.15` voxels.
   - Fresh-instance reverse-order replay of two scored pairs (`pair_55` Block 5, `pair_30` Block 3): reproduces `u`, `v`, and all three offset tables within `<= 1e-5` voxels.
   - Resource budgets: wall time `<= 480s`, peak RSS `<= 3.0 GiB`, peak PyTorch CUDA allocation `<= 2.0 GiB`.

---

## 3. Discrimination Controls Matrix (Against Frozen `/tests/test.sh`)

All 5 private wrong controls (stored under `authoring/.../b-controls/r1/` and `a-controls/r0_winner/`, never inside `tasks/.../`) were executed against the frozen `/tests/test.sh` in a throttled `--cpus=2 --gpus all` container. All 5 failed decisively with `reward = 0.0`:

| Candidate | Reward | Pass / Total | Wall (s) | Pooled A (µm) | Pooled B (µm) | Pooled C | Pooled D | Pooled E (µm) | Pooled F (µm) | Failure Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Contract Limit (Pooled)** | — | — | `<=480` | `<=0.02621` | `<=0.05335` | `<=0.02107` | `<=0.03758` | `<=0.001594` | `<=0.01584` | All 107 mandatory checks |
| **Harbor `oracle`** | **1.0** | **107 / 107** | **19.77** | **0.02035** | **0.04178** | **0.01597** | **0.02630** | **0.000432** | **0.00931** | **PASS (0 failures)** |
| Control 1: `nop` (starter) | **0.0** | 77 / 107 | 25.48 | 0.09868 | 0.29934 | 0.05216 | 0.08400 | 0.000000 | 0.12188 | Fails 30/36 SLAs (A,B,C,D,F across all 6 scopes) |
| Control 2: `ctrl2_bypass` (overrides `forward`) | **0.0** | 5 / 8 | 0.30 | N/A | N/A | N/A | N/A | N/A | N/A | Caught by fixed-method override, loss/grad equiv, CUDA check |
| Control 3: `ctrl3_naive_decoupled` (naive GD + raw slice median + `-field`) | **0.0** | 77 / 107 | 72.36 | 0.08446 | 0.17525 | 0.04582 | 0.07461 | 0.000623 | 0.02563 | Fails 30/36 SLAs (A,B,C,D,F across all 6 scopes) |
| Control 4: `ctrl4_strong_competent_baseline` (multi-res Adam + isotropic Gaussian smooth + Huber-Tikhonov per-slice rectify + 10-step FP inverse) | **0.0** | 71 / 107 | 34.28 | 0.04366 | 0.06648 | 0.05065 | 0.09749 | 0.002527 | 0.02769 | Passes all 71 non-SLA checks; **fails 36/36 SLAs** (all 6 metrics & all 6 scopes by `-15.8%` to `-168.7%`) |
| Control 5: `r0_winner` (archived Round-0 `gpt-6.2-sol medium` winner) | **0.0** | 71 / 107 | 32.54 | 0.10227 | 0.17451 | 0.05900 | 0.10957 | 0.002363 | 0.12188 | Passes all 71 non-SLA checks; **fails 36/36 SLAs** (all 6 metrics & all 6 scopes by `-13.5%` to `-766.6%`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

- **`oracle`**: `reward.txt = 1.0`, `107 / 107` pass, `0` Harbor exceptions, verifier wall time **`19.77s`** (`30.3x` below `600s` verifier timeout, well above the `>= 4x` budget rule), total candidate CUDA time **`5211.6 ms`**, peak RSS **`1.857 GiB`** (`<= 3.0 GiB`), peak CUDA allocation **`0.168 GiB`** (`<= 2.0 GiB`), exact replay diff `0.00e+00`, identical-frame `max|u|=0.01252`, `max|v|=0.01250` (`<= 0.15`), sensor equivalence `loss_diff=0.00e+00, grad_diff=0.00e+00`.
- **`nop`**: `reward.txt = 0.0`, `77 / 107` pass (30/36 SLA failures), `0` Harbor exceptions, verifier wall time **`51.94s`**.

### Oracle Headroom Across All 36 Mandatory SLA Cells

Every continuous SLA cell satisfies the fair `>= 15%` oracle headroom requirement (minimum headroom **`+17.99%`**, binding Pooled axes `A = +22.4%`, `B = +21.7%`, `C = +24.2%`):

| Scope | A (µm) / Limit (Headroom) | B (µm) / Limit (Headroom) | C / Limit (Headroom) | D / Limit (Headroom) | E (µm) / Limit (Headroom) | F (µm) / Limit (Headroom) |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled** | `0.02035 / 0.02621` (**+22.4%**) | `0.04178 / 0.05335` (**+21.7%**) | `0.01597 / 0.02107` (**+24.2%**) | `0.02630 / 0.03758` (**+30.0%**) | `0.00043 / 0.00159` (**+72.9%**) | `0.00931 / 0.01584` (**+41.2%**) |
| **Low slip** | `0.01955 / 0.02557` (**+23.5%**) | `0.03343 / 0.04622` (**+27.7%**) | `0.01550 / 0.02133` (**+27.4%**) | `0.02454 / 0.03624` (**+32.3%**) | `0.00041 / 0.00142` (**+71.5%**) | `0.00667 / 0.01416` (**+52.9%**) |
| **High slip** | `0.02155 / 0.02823` (**+23.7%**) | `0.05429 / 0.06620` (**+18.0%**) | `0.01667 / 0.02153` (**+22.6%**) | `0.02894 / 0.04110` (**+29.6%**) | `0.00047 / 0.00191` (**+75.3%**) | `0.01327 / 0.01899` (**+30.1%**) |
| **Strong attenuation** | `0.02323 / 0.03129` (**+25.8%**) | `0.04874 / 0.06498` (**+25.0%**) | `0.01766 / 0.02439` (**+27.6%**) | `0.02966 / 0.04323` (**+31.4%**) | `0.00043 / 0.00164` (**+73.5%**) | `0.01102 / 0.01715` (**+35.8%**) |
| **Mild attenuation** | `0.01843 / 0.02354` (**+21.7%**) | `0.03713 / 0.04703` (**+21.0%**) | `0.01484 / 0.01942` (**+23.6%**) | `0.02406 / 0.03482` (**+30.9%**) | `0.00043 / 0.00161` (**+73.2%**) | `0.00817 / 0.01543` (**+47.1%**) |
| **High precision** | `0.01855 / 0.02447` (**+24.2%**) | `0.03759 / 0.05003` (**+24.9%**) | `0.01504 / 0.01986` (**+24.3%**) | `0.02479 / 0.03550` (**+30.2%**) | `0.00043 / 0.00164` (**+73.7%**) | `0.00825 / 0.01527` (**+46.0%**) |

---

## 5. Verdict

All blind verification, anti-bypass, physical/diffeomorphic invariant, discrimination (5/5 wrong controls including `strong_competent_baseline` and Round-0 `r0_winner` failing `0.0`), and native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`) gates pass with zero defects. Status: **`ready_for_c`**.
