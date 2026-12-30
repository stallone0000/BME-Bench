# Role B Blind Independent Grader & Verification Report

Task ID: `bme-179-miccai-psct-net-geometry-aware-ped`  
Theme / Stack: `T02_BIIP_TECH` / `imaging-gpu` (`linux/arm64`, NVIDIA GB10, Harbor 0.28.0)

## 1. Pre-Check & Real-BME-Systems Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited strictly prior to inspecting `solution/` or prior test artifacts:

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified exact SHA-256 agreement with `PUBLIC-HANDOFF.md` across all 9 public files; zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Docker & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user for Harbor Codex compatibility, compiles `rays.cu` (`sm_121`) into `/opt/rays.so`, and records integrity hashes in `/opt/scanner.sha256`. `environment/docker-compose.yaml` matches the authorized single-GPU reservation template.
- **Authenticity**: Genuine CUDA cone-beam DRR forward/adjoint ray-marching (`rays.cu`, `geometry.py`) coupled with calibrated differentiable backprojection (`DRRBackProject`, `Backprojector`) and model-based two-view cranial attenuation reconstruction under beam hardening, two-exposure motion ghosting, continuous subpixel drift, readout stripes, bipolar impulses, missing bands, and combinatorial suture localization.
- **Contract Clarity**: `CONTRACT.md` specifies all coordinates, units, voxel/detector pitches, step size, trilinear rule, `0.001 mm` cutoff, bilinear zero-extension shift direction, mode structure, metric definitions (`R`, `E`, `L`, `A`, `B`), averaging order (`float32` per-case, `float64` within-regime and equal-weight across 12 regimes), and unrounded SLA ceilings without ambiguity.

## 2. Independent Hidden Verifier Architecture (`tests/`)

The hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/phantom_gen.py`) executes freshly inside the Harbor `main` container on CUDA device 0 with `allow_internet = false`, `trap cleanup EXIT`, scanner SHA-256 integrity enforcement, crash/OOM guards, and emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 175/175 checks pass, else `0.0`).

### Test Families (15 Families, 175 Checks Total)

1. **`F01_operator_adjoint` (7 checks)**:
   - Calibrated `DRRBackProject.apply(projection, camera)` and averaged `Backprojector(camera)(first, second)` forward + VJP across `C ∈ {1, 2, 3}`, signed features, `(16, 20)` and `(40, 52)` geometries, noncontiguous inputs and `grad_outputs`, oblique/shifted poses with missing rays (`W == 0 ≤ 0.001 mm`) injected with `±6.5` values.
   - Elementwise tolerance `≤ 2e-6 + 2e-4 * |expected|`, inner-product adjoint identity `⟨P(y), g⟩ == ⟨y, Pᵀ(g)⟩`, acquisition-order sensitivity, partition-of-unity conservation (`Σ P(e_r) == 1.0` for active ray, `0.0` for cutoff ray), channel independence, and read-only input/camera immutability.
2. **`F02_schema_physics_antibypass` (5 checks)**:
   - Scanner SHA-256 & non-monkeypatch integrity check (`geometry.DRRProjector.trace/forward/adjoint`).
   - Plain `torch.Tensor`, `cuda:0`, `float32`, shape `(40, 40, 40)`, finite, range `[0, 1]`, **exact zero wherever `atlas == 0`**.
   - Read-only input/camera immutability, determinism & zero cross-case state leakage (`Case A -> Case B -> Case A`), and anti-bypass verification confirming `refine()` invokes `camera.trace` on GPU and responds non-trivially to observation changes.
3. **`R01`–`R12` Quantitative Clinical/Physical Regimes (12 regimes × 12 cases = 144 per-case physical checks + 12 regime SLA gates = 156 checks)**:
   - Each case independently synthesizes a randomized asymmetric thin-cortex pediatric skull atlas (4×4×4 sub-voxel partial volume, basal opening + foramen magnum), 18 orthogonal spatial density modes (orthogonal to `atlas` so global gain `g` is identifiable), 10 physical inner/outer wall partial-volume derivative modes, 350 local suture deficit modes (`5 regions × 5 nearby candidate tracks × 14 consecutive sites`, non-positive, zero outside `atlas > 0`), and `3×3×3` zero-padded texture (`σ = 0.085`, divisor 27).
   - **12 Regimes**:
     - `R01_mild_drift`: baseline moderate noise/drift, 1–2 sutures.
     - `R02_severe_hardening`: strong nonlinear beam hardening `k ∈ [0.028, 0.040]`, full gain swing `[0.90, 1.10]`.
     - `R03_heavy_ghosting`: heavy secondary motion weight `w1 ∈ [0.38, 0.49]`, integer shifts `3–5 px`.
     - `R04_subpixel_drift_oblique`: continuous main shift `|du0|,|dv0| ∈ [0.45, 0.75]` + oblique poses (`±0.15 rad`, `±6.5 mm`).
     - `R05_heavy_impulses`: severe unflagged bipolar impulses `p ∈ [0.10, 0.15]`, magnitude `3–6 mm`.
     - `R06_stripe_offsets`: strong correlated row/column offsets `σ_rc ∈ [0.45, 0.60] mm`.
     - `R07_missing_bands`: 2–3 horizontal/vertical blind detector bands removing 12–20% of pixels (`valid = False`).
     - `R08_high_noise_low_snr`: elevated Gaussian read noise `σ ∈ [0.43, 0.50] mm`.
     - `R09_multi_suture_dense`: 4–5 active suture regions simultaneously.
     - `R10_zero_suture_specificity`: intact vault (0 active sutures) under elevated ghosting, hardening, stripes, impulses.
     - `R11_thin_cortex_random_dropouts`: thinner pediatric cortex + 10–16% random scattered pixel dropouts.
     - `R12_full_compound_stress`: compound multi-degradation stress across all physical mechanisms with 3–4 sutures.
4. **`F15_pooled_sla_and_resources` (7 checks)**:
   - Equal-weight `float64` pooled means across all 12 regimes vs all 6 `CONTRACT.md` pooled limits, plus memory budget enforcement (`PyTorch peak reserved VRAM ≤ 2.0 GiB`, `RSS + VRAM ≤ 3.0 GiB`).

## 3. Discrimination Control Matrix (Final Frozen Verifier)

All 6 wrong controls (stored privately under `authoring/.../b-controls/` and `a-controls/`, never inside `tasks/`) failed `0.0` decisively:

| Control | Description | Reward | Checks Passed | Failed Families (Regimes) | Vol (`≤0.0386`) | Exc (`≤0.0607`) | Mis (`≤0.0676`) | Edg (`≤0.0540`) | A (`≤0.02115`) | B (`≤0.0236`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` | Untouched starter workspace | `0.0` | 149 / 175 | 15 (12) | 0.14201 | 0.41902 | 0.16891 | 0.16725 | 0.10448 | 0.09491 |
| `c2_bypass` | Standalone bypass ignoring CUDA scanner | `0.0` | 149 / 175 | 15 (12) | 0.16402 | 0.43551 | 0.15163 | 0.19042 | 0.14023 | 0.13351 |
| `c3_naive` | Calibrated lift + linear L2 ridge on `modes[:28]` | `0.0` | 157 / 175 | 13 (12) | 0.16643 | 0.37446 | 0.22409 | 0.21061 | 0.11387 | 0.10703 |
| `c4_strong` | Calibrated lift + Huber IRLS + hardening + subpixel shift + stripes + combinatorial suture search (no ghosting) | `0.0` | 157 / 175 | 13 (12) | 0.13888 | 0.33967 | 0.22777 | 0.16958 | 0.09574 | 0.08907 |
| `c4b_ghost_decoupled` | Full physics incl. ghosting, hardening, subpixel shift, stripes, Huber IRLS, MAP `modes[:28]`, suture search (2-stage decoupled) | `0.0` | 157 / 175 | 13 (12) | 0.08075 | 0.27087 | 0.09464 | 0.10509 | 0.05018 | 0.04744 |
| `c5_joint_tv` | Ultra-strong joint 2-view Gauss-Newton + motion search + analytic Jacobians + robust IRLS + reweighted TV + interval projection + debiasing | `0.0` | 162 / 175 | 10 (9) | **0.03992** | **0.06650** | **0.12944** | **0.05713** | 0.01903 | 0.02007 |

Even the ultra-strong joint two-view TV baseline (`c5_joint_tv`) failed 4 pooled axes (`vol`, `exc`, `mis`, `edg`) and 9 distinct regimes (`R02`, `R03`, `R05`, `R06`, `R07`, `R08`, `R09`, `R11`, `R12`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively via `harbor run -e docker -a oracle` and `-a nop` with zero exceptions:

- **Harbor `oracle`**: `reward.txt = 1.0`, `175/175` checks passed, `0` Harbor exceptions, verifier elapsed **`77.278 s`** (`7.76×` headroom under `verifier.timeout_sec = 600.0 s`), peak CUDA reserved VRAM **`0.826 GiB / 2.0 GiB`**, combined RSS + VRAM **`2.488 GiB / 3.0 GiB`**.
- **Harbor `nop`**: `reward.txt = 0.0`, `149/175` checks passed (`26` failures across `F01`, `F02`, `R01`–`R12`, `F15`), `0` Harbor exceptions, verifier elapsed `26.500 s`.

### Oracle Quantitative Headroom Table

| Axis | Limit | Oracle Value | Headroom | Binding Regime (Worst) |
|---|---:|---:|---:|---|
| Pooled Volume `R(X,T)` | 0.03860 | 0.028942 | **+25.02%** | — |
| Pooled Excess `L(X−T)` | 0.06070 | 0.049661 | **+18.19%** | — |
| Pooled Missing `L(T−X)` | 0.06760 | 0.049760 | **+26.39%** | — |
| Pooled Edges `R(E(X),E(T))` | 0.05400 | 0.043947 | **+18.62%** | — |
| Pooled Measured `R(A(X),A(T))` | 0.02115 | 0.014526 | **+31.32%** | — |
| Pooled Withheld `R(B(X),B(T))` | 0.02360 | 0.014696 | **+37.73%** | — |
| Worst-Regime Volume | 0.04400 | 0.031304 | **+28.85%** | `R07_missing_bands` |
| Worst-Regime Excess + 2H | 0.20200 | 0.157759 | **+21.90%** | `R07_missing_bands` |
| Worst-Regime Missing + 2H | 0.21200 | 0.160092 | **+24.48%** | `R02_severe_hardening` |
| Worst-Regime Edges | 0.06200 | 0.047435 | **+23.49%** | `R07_missing_bands` |
| Worst-Regime Measured `A` | 0.02540 | 0.016569 | **+34.77%** | `R10_zero_suture_specificity` |
| Worst-Regime Withheld `B` | 0.02760 | 0.016869 | **+38.88%** | `R10_zero_suture_specificity` |

Every binding continuous axis sits cleanly in the `18%–24%` fair headroom sweet spot (`>= 15%` across all 12 axes).

### Per-Regime Oracle Breakdown

| Regime | Vol | Exc + 2H | Mis + 2H | Edg | A | B | Pass |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `R01_mild_drift` | 0.02334 | 0.10503 | 0.10724 | 0.03486 | 0.01197 | 0.01201 | PASS |
| `R02_severe_hardening` | 0.03087 | 0.15121 | 0.16009 | 0.04715 | 0.01458 | 0.01530 | PASS |
| `R03_heavy_ghosting` | 0.02702 | 0.13119 | 0.12903 | 0.04121 | 0.01297 | 0.01328 | PASS |
| `R04_subpixel_drift_oblique` | 0.02688 | 0.12901 | 0.12607 | 0.04142 | 0.01324 | 0.01346 | PASS |
| `R05_heavy_impulses` | 0.02759 | 0.13146 | 0.13298 | 0.04285 | 0.01326 | 0.01341 | PASS |
| `R06_stripe_offsets` | 0.02802 | 0.13431 | 0.13337 | 0.04337 | 0.01344 | 0.01401 | PASS |
| `R07_missing_bands` | 0.03130 | 0.15776 | 0.14959 | 0.04744 | 0.01616 | 0.01543 | PASS |
| `R08_high_noise_low_snr` | 0.02957 | 0.14264 | 0.13988 | 0.04515 | 0.01486 | 0.01522 | PASS |
| `R09_multi_suture_dense` | 0.03063 | 0.15271 | 0.14682 | 0.04629 | 0.01522 | 0.01544 | PASS |
| `R10_zero_suture_specificity` | 0.03025 | 0.13585 | 0.13734 | 0.04580 | 0.01657 | 0.01687 | PASS |
| `R11_thin_cortex_random_dropouts` | 0.03118 | 0.13512 | 0.13815 | 0.04474 | 0.01642 | 0.01673 | PASS |
| `R12_full_compound_stress` | 0.03063 | 0.14435 | 0.15127 | 0.04708 | 0.01561 | 0.01520 | PASS |

## 5. Docker Hygiene & Final Status

- Temporary manual verification image `bmebench-b-bme-179-miccai-psct-net-geometry-aware-ped:verify` removed (`docker rmi -f`); zero `bme-179` images remain.
- All private wrong controls reside solely under `authoring/bme-179-miccai-psct-net-geometry-aware-ped/b-controls/`.
- Verdict: **`ready_for_c`**.
