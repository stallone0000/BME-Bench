# Role B Blind Independent Verifier Report — `bme-198-miccai-2-tokenizer-differentiable`

## 1. Pre-Check & Authenticity Audit (Blind Phase)
- **Public View & Checksum Integrity**: All 10 agent-visible files matched `PUBLIC-HANDOFF.md` SHA-256 checksums verbatim.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, or `environment/**`. Unchanged `tests/NOTICE` preserved untouched.
- **Dockerfile & Runtime Compliance**: Uses authorized `bmebench-base-neuro-signal:arm64` base image, default root user, and 2-thread CPU environment variables.
- **Real-BME-Systems Authenticity**: Verified genuine upstream PyTorch modules (`RelativeMultiheadAttention`, `SpatioTemporalSignificanceScoring`, `DifferentiableTokenSelection`, `DynamicMultiScalePooling`, `MultiHeadCrossAttention`) wired through `codec/reader.py` for 3D volumetric CT patch encoding, shared 24-slot multi-scale compression (`1x`/`2x`/`4x` pooling), and second-order differentiable clinical query readout.
- **Contract Clarity**: `CONTRACT.md` unambiguously specifies scan conventions, fixed operators, bounds (`field in [-60, 60]`, `masses in [-20, 20]`), independent-gate differentiation (no prior renormalization), tolerance (`2e-9 + 2e-8 * |ref|`), and all 8 pooled/worst quality limits across 12 scans.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Built blindly from `CONTRACT.md` and `environment/**` without reading `solution/` or prior test scripts:
- `tests/reference_ops.py`: Independent frozen implementation of all upstream fixed operators (`patches`, `pack`, `read`), independent double-precision second-order autograd reference (`ref_response_autograd` via `torch.autograd.grad(..., create_graph=True)`), and frozen SHA-256 hashes for unchanged files and extension-point prefixes.
- `tests/clinical_phantoms.py`: Deterministic CPU `float64` synthetic 3D CT benchmark generator producing **12 hidden scans across 6 distinct clinical/physical regimes** plus minimal/maximal boundary cases (`M=1`, `M=128`, `T=6`, `|q|=5.0`).
- `tests/verify_suite.py`: Evaluates **38 mandatory hidden checks across 10 test families**, writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff `38/38` pass, else `0.0`).
- `tests/test.sh`: Executable Harbor main-container entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread caps, crash-safe fallback JSON + `0.0` reward).

### Hidden Test Families (10 Families, 38 Mandatory Cases)
1. `integrity_anti_bypass` (6 cases): Exact SHA-256 of `codec/__init__.py`, `codec/reader.py`, `codec/rma.py`; exact prefix bytes up to `# === Extension point ===` of `codec/svr.py` and `codec/tta.py`; import and anti-monkeypatch verification.
2. `interface_determinism_resources` (4 cases): Stateless determinism across interleaved scans (`Scan 0 -> all 12 -> Scan 0`), minimal valid boundary scan (`T=6, H=16, W=16, M=1`), CPU thread cap (`<= 2`), and peak RSS memory budget (`<= 3072 MiB`).
3. `differentiable_readout_autograd` (8 cases): Independent second-order differentiation of `(z, y, j)` and all 5 contraction gradients `(gx, gq, gg, gfield, gmasses)` with fixed standard normal cotangents (`atol=2e-9, rtol=2e-8`), input immutability, and PSD/symmetry invariants on `j[:, :4, :4]` across 4 calibrated regimes (`S01, S04, S09, S12`), independently scaled unnormalized gates (catches accidental prior renormalization), `M=1` extreme `|q|=5.0`, `M=128` extreme stability, and tied zero-logit degeneracy.
4. `regime_thorax_nodule` (2 scans: `S01`, `S02`): Chest CT (`T=10..14`, `sz=1.5..2.0 mm`, `M=44..48`) with lungs, mediastinum, spine, solid/ground-glass nodules, and fine-dominant mixed gates.
5. `regime_abdomen_multiphase` (2 scans: `S03`, `S04`): Contrast-enhanced abdominal CT (`T=12..16`, `sz=2.5..3.0 mm`, `M=42..44`) with liver, spleen, tortuous aorta, and hypo/hypervascular hepatic lesions activating the narrow `(100, 140)` HU window.
6. `regime_neuro_hemorrhage` (2 scans: `S05`, `S06`): Cranial CT (`T=10..12`, `sz=2.0..2.5 mm`, `M=42..46`) with dense skull vault (`1120 HU`), CSF ventricles (`8 HU`), acute hemorrhage (`74 HU`), and focal calcification (`460 HU`).
7. `regime_vascular_cta` (2 scans: `S07`, `S08`): Thin-slice (`sz=1.0..1.2 mm`, `T=18..22`, `M=42..48`) CTA with tortuous vessels and calcified plaques stressing strong temporal-attention coupling.
8. `regime_coarse_drift` (2 scans: `S09`, `S10`): Thick-slice (`sz=4.5..5.0 mm`, `T=10..12`, `M=40`) non-stationary thoracoabdominal transition (diaphragm, air-fluid stomach level, z-attenuation drift) with heavy pair+quartet gates.
9. `regime_lowsnr_artifact` (2 scans: `S11`, `S12`): Large-grid (`32x32..36x36`, `M=44..50`) low-dose noisy CT (`sigma=52 HU`) with metallic implant (`1650 HU` exceeding clip bound) and directional streak artifacts.
10. `global_pooled_and_worst_slas` (8 cases): Unrounded inclusive verification of all 4 pooled and 4 worst-scan `CONTRACT.md` limits across the 12 scans.

## 3. Discrimination Control Matrix (7 Independent Wrong Controls)
All control scripts live privately in `authoring/bme-198-miccai-2-tokenizer-differentiable/b-controls/` and were executed against the frozen `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread caps):

| Control | Description | Pass / Total | Reward | Pooled `(z / loc / att / j)` | Worst `(z / loc / att / j)` | Failed Families |
|---|---|---:|---:|---|---|---|
| `ctrl1_nop` | Untouched starter workspace | 8 / 38 | **0.0** | N/A | N/A | 9/10 (all except integrity) |
| `ctrl2_standalone_bypass` | Tampered `codec/reader.py` + zero `field, masses` | 17 / 38 | **0.0** | `0.659 / 0.280 / 0.118 / 0.101` | `0.770 / 0.315 / 0.149 / 0.104` | `integrity_anti_bypass`, all 6 regimes, global SLAs |
| `ctrl3_decoupled_kmeans_mass` | Exact `tta.response` + weighted hierarchical k-means++ + L-BFGS `masses` | 18 / 38 | **0.0** | `0.05354 / 0.04770 / 0.01855 / 0.02197` | `0.06696 / 0.05619 / 0.02775 / 0.02670` | All 6 clinical regimes, all 8 global SLAs |
| `ctrl4_strong_zy_only` | Exact `tta.response` + 2-stage joint `(field, masses)` L-BFGS on `(z, y)` only (no `j`) | 20 / 38 | **0.0** | `0.00404 / 0.00989 / 0.00532 / 0.01065` | `0.00558 / 0.01147 / 0.00700 / 0.01250` | All 6 clinical regimes, `loc`/`att`/`j` pooled & worst |
| `ctrl5_strong_fine_only` | Exact `tta.response` + 2-stage joint `(z, y, j)` L-BFGS ignoring pair/quartet `gates` | 18 / 38 | **0.0** | `0.09621 / 0.05186 / 0.02315 / 0.01901` | `0.13509 / 0.06263 / 0.03348 / 0.02295` | All 6 clinical regimes, all 8 global SLAs |
| `ctrl6_renorm_prior_bug` | Joint `(z, y, j)` solver + buggy `tta.response` renormalizing `prior` | 14 / 38 | **0.0** | `0.00455 / 0.00852 / 0.00513 / 0.00766` | `0.00570 / 0.01012 / 0.00726 / 0.00882` | `differentiable_readout_autograd` (8/8 fail), all 6 regimes, SLAs |
| `ctrl7_strong_2stage_lbfgs` | **Strong competent baseline**: exact `tta.response` (8/8 autograd pass) + deterministic stateless 2-stage quadratic-feature + full-field L-BFGS on `(z, y, j)` with true `gates` | 22 / 38 | **0.0** | `0.00455 / 0.00853 / 0.00514 / 0.00768` | `0.00577 / 0.01028 / 0.00731 / 0.00879` | All 6 clinical regimes, `loc`/`att`/`j` pooled & worst |

Every single wrong control — including the full bug-free 2-stage joint `(z, y, j)` L-BFGS baseline (`ctrl7_strong_2stage_lbfgs`) — fails decisively (`reward = 0.0`) across multiple competing error axes and all 6 clinical regimes.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `38/38` PASS, `0` exceptions, verifier runtime **`30.955s`** (total job `49s`; `verifier.timeout_sec = 600s` provides **`19.4x`** timeout margin), peak RSS **`568.72 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `8/38` PASS / `30/38` FAIL, `0` exceptions, verifier runtime **`0.194s`** (total job `19s`).

### Oracle Quantitative SLA & Headroom Table

| Error Group | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst Oracle | Worst Limit | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Log evidence (`z`) | 0.00442 | 0.00585 | **+24.5%** | 0.00534 | 0.00685 | **+22.0%** |
| Location (`y[:, :3]`) | 0.00516 | 0.00730 | **+29.3%** | 0.00597 | 0.00803 | **+25.6%** |
| Attenuation & windows (`y[:, 3:]`) | 0.00321 | 0.00494 | **+35.0%** | 0.00409 | 0.00580 | **+29.5%** |
| Query sensitivity (`j`) | 0.00502 | 0.00645 | **+22.1%** | 0.00611 | 0.00728 | **+16.1%** |

All 8 continuous SLAs clear the `>= 15%` headroom requirement, with the binding axes (`query_sensitivity` and `log_evidence`) squarely in the `16.1%–24.5%` sweet spot.

### Per-Scan Oracle Breakdown (12 Scans, 6 Regimes)
| Scan | Regime | Runtime (s) | `z` | `loc` | `att` | `j` |
|---|---|---:|---:|---:|---:|---:|
| `S01_thorax_nodule_A` | `regime_thorax_nodule` | 2.22 | 0.00462 | 0.00524 | 0.00264 | 0.00488 |
| `S02_thorax_nodule_B` | `regime_thorax_nodule` | 1.35 | 0.00304 | 0.00371 | 0.00278 | 0.00423 |
| `S03_abdomen_liver_A` | `regime_abdomen_multiphase` | 2.08 | 0.00475 | 0.00556 | 0.00374 | 0.00533 |
| `S04_abdomen_liver_B` | `regime_abdomen_multiphase` | 1.39 | 0.00461 | 0.00592 | 0.00375 | 0.00540 |
| `S05_neuro_hem_A` | `regime_neuro_hemorrhage` | 1.18 | 0.00435 | 0.00529 | 0.00317 | 0.00491 |
| `S06_neuro_hem_B` | `regime_neuro_hemorrhage` | 1.45 | 0.00399 | 0.00460 | 0.00210 | 0.00432 |
| `S07_vascular_cta_A` | `regime_vascular_cta` | 1.47 | 0.00483 | 0.00558 | 0.00380 | 0.00509 |
| `S08_vascular_cta_B` | `regime_vascular_cta` | 1.75 | 0.00410 | 0.00479 | 0.00329 | 0.00462 |
| `S09_coarse_drift_A` | `regime_coarse_drift` | 3.04 | 0.00534 | 0.00597 | 0.00409 | 0.00571 |
| `S10_coarse_drift_B` | `regime_coarse_drift` | 3.16 | 0.00492 | 0.00579 | 0.00369 | 0.00611 |
| `S11_lowsnr_metal_A` | `regime_lowsnr_artifact` | 3.87 | 0.00436 | 0.00466 | 0.00284 | 0.00488 |
| `S12_lowsnr_metal_B` | `regime_lowsnr_artifact` | 1.62 | 0.00407 | 0.00479 | 0.00263 | 0.00478 |

## 5. Verdict
**`ready_for_c`**: The task is authentic, leak-free, cleanly specified, strongly discriminating against all 7 wrong controls (including strong competent joint baselines), and verified end-to-end under Harbor 0.28.0 (`oracle = 1.0`, `nop = 0.0`, `0` exceptions). Temporary Docker verification image `bmebench-b-bme-198-miccai-2-tokenizer-differentiable:verify` was removed cleanly.
