# BME-Bench Role B Independent Verification Report (Round 1)

- **Task ID**: `bme-198-miccai-2-tokenizer-differentiable`
- **Theme / Stack**: `T11_BHI` / `neuro-signal`
- **Status**: `ready_for_c`
- **Blind Independence**: Hidden verifier (`tests/hidden_reference.py`, `tests/hidden_phantoms.py`, `tests/run_verifier.py`, `tests/test.sh`) was designed and implemented strictly from the agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/codec/*`, `environment/smoke.py`) without ever reading `solution/`.

---

## 1. Pre-Check: Anonymity, Upstream Authenticity & Contract Audit

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all public SHA-256 digests match `PUBLIC-HANDOFF.md` exactly; regex audit across `instruction.md`, `task.toml`, `environment/**`, and `tests/` (excluding preserved upstream MIT `tests/NOTICE`) confirmed zero paper/author/venue/DOI/arXiv/GitHub/local-path leaks.
- **Dockerfile & Base Image**: Uses authorized `bmebench-base-neuro-signal:arm64` base image with default root user and 2-thread CPU environment variables (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Integrates real upstream PyTorch vision/sequence modules (`RelativeMultiheadAttention`, `SpatioTemporalAttentionLayer`, `SpatioTemporalSignificanceScoring`, `DifferentiableTokenSelection`, `DynamicMultiScalePooling`, `MultiHeadCrossAttention`) into registered 4-phase CT enhancement memory calibration (`calibrate`) and reverse-differentiable query readout + covariance Jacobian (`response`).
- **Contract Clarity**: `CONTRACT.md` is unambiguous across acquisition geometry, 8-channel windowing, top-2 sparse track saliency (`logsumexp` + deterministic smaller-index tie break), pre-`peak_hold` disjoint pair/quartet pooling, 7 exact fine-block conservation equalities (`<= 2e-8`), PSD + 5-leaf reverse-autograd readout tolerances (`2e-9 + 2e-8 |ref|`), and all 5 pooled/worst RMS quality limits.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Harbor 0.28.0 copies `tests/` to `/tests/` inside the main container and runs `/tests/test.sh` offline (`allow_internet = false`) with cleanup trap (`trap cleanup EXIT`) and 2 CPU threads.

| File | Role |
|---|---|
| `tests/hidden_reference.py` | Independent implementations of `patches`, `peak_hold`, `series_pack`, `response`, `dense_target`, SHA-256 immutable file & `# === Extension point ===\n` prefix verification, conservation checker, PSD checker, and elementwise tolerance checker. |
| `tests/hidden_phantoms.py` | Deterministic generators for 12 clinical multiphase CT studies (6 regimes × 2 studies), minimum-size identical-phase interface case (`T=6, H=W=16, M=1`), and 6 adversarial autograd/readout cases. |
| `tests/run_verifier.py` | Isolated verifier running all 42 hidden checks across 12 families, enforcing anti-monkeypatch invariants, peak RSS `<= 3 GiB`, and writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |
| `tests/test.sh` | Executable entry point (`chmod +x`) handling thread caps, temp cleanup, and crash-safe `0.0` fallback output. |
| `tests/NOTICE` | Preserved untouched upstream MIT license notice. |

### Hidden Verification Families (42 Mandatory Checks)

1. **`upstream_integrity` (4 checks)**: Full SHA-256 verification of `__init__.py`, `rma.py`, `reader.py`; byte-exact prefix verification through `# === Extension point ===\n` of `svr.py` and `tta.py`; `reader.patches` parity against independent reference (`max_abs_diff = 0.0`); pre/post-call `__code__` anti-monkeypatch check on all fixed operators.
2. **`interface_and_determinism` (2 checks)**: Minimum-size identical-phase interface case (`T=6, H=W=16, M=1`: ordinary tuple return, dense strided CPU float64, finite, range bounds `[-60, 60]`/`[-20, 20]`, zero input mutation, PSD readout) and interleaved repeat determinism check (Study 0 -> 11 intervening studies + scrambled global RNG -> Study 0, agreement `<= 1e-12`).
3. **`differentiable_readout` (6 adversarial autograd checks)**:
   - `readout_min_m1`: `M=1` with unnormalized column-scaled gates `[1.45, 0.82, 1.68]`.
   - `readout_saliency_ties`: Exact 4-way saliency ties across tracks (smaller index wins; unselected tracks carry zero weight/gradient).
   - `readout_peak_ties`: Exact `delta == peak` ties across phases 1->2 and 1->3 (gradient routes strictly to earlier peak).
   - `readout_extreme_logits_m128`: Max `M=128`, exact `±60.0` field logits, exact `±20.0` mass logits, boundary queries `±5.0`, scaled gates `[0.80, 1.70, 1.25]`.
   - `readout_washout_crossover`: Mixed arterial-washout and delayed-progressive tracks across all 4 phases.
   - `readout_skewed_prior_psd`: Extreme `±20` skewed block priors with `M=64`, verifying `reader.read` parity, PSD asymmetry `<= 1e-10`, min eigenvalue `>= -1e-10`, and all 5 leaf gradients (`x, questions, gates, field, masses`).
4. **`conservation` (12 checks)**: Exact 7-moment fine-block conservation (`x, y, z` at baseline + channel 3 attenuation at all 4 phases, `<= 2e-8`) across all 12 scored studies.
5. **Six Adversarial Clinical Multiphase CT Regimes (12 study checks + 5 pooled checks)**:
   - `regime_hypervascular_hcc_washout` (2 studies: `10×28×32 s=2.5 M=28`, `14×32×36 s=2.0 M=36`): Cirrhotic liver with multifocal LI-RADS arterial-hyperenhancing HCC nodules washing out on venous/delayed next to venous-peaking parenchyma and benign cyst.
   - `regime_delayed_fibrotic_crossover` (2 studies: `12×28×32 s=3.0 M=32`, `16×36×32 s=1.8 M=40`): Progressive delayed-enhancing cholangiocarcinoma/hemangioma (`p=3` peak) juxtaposed against arterial-washout shunt (`p=1` peak) — maximal non-comonotonic `peak_hold` Jensen gap.
   - `regime_multiscale_gate_skew` (2 studies: `10×28×32 s=3.5 M=32`, `14×32×36 s=2.2 M=44`): Thoracoabdominal junction (aerated basal lung `-765 HU`, pleural effusion `14 HU`, liver dome nodule) with pair/quartet-heavy multiscale gates testing pooling hierarchy coherence.
   - `regime_high_contrast_calc_metal` (2 studies: `12×32×36 s=2.5 M=36`, `16×36×40 s=1.6 M=44`): Aortoiliac CTA with bowel gas (`-940 HU`), arterial bolus (`340 HU`), calcified plaque (`1150 HU`), and clipped metallic clip (`1850 HU` -> `1500 HU` in ch3).
   - `regime_anisotropic_slice_spacing` (2 studies: thin-slice `24×32×32 s=1.0 M=40 P=1536` vs thick-slice wide-FOV `8×44×48 s=5.0 M=36 P=1056`): Stress-tests temporal attention width extremes (`3.2` vs `0.64` slices) and large track counts (`L=6144`).
   - `regime_low_snr_renal_excretory` (2 studies: `12×32×36 s=2.0 M=44`, `16×36×36 s=2.4 M=56`): Low-dose quantum noise (`sigma=22 HU`) with hypervascular RCC (`p=1` peak) and delayed excretory renal pelvis opacification (`315 HU` at `p=3`).
6. **`resource_budget` (1 check)**: Peak process RSS `<= 3072 MiB`.

---

## 3. Discrimination Control Matrix (6 Independent Round-1 Controls)

All controls were executed privately in `authoring/bme-198-miccai-2-tokenizer-differentiable/b-controls/r1/` against the exact frozen `tests/` inside Docker (`--cpus=2`, 2-thread caps).

| Control | Strategy | Reward | Pass / Total | Pooled `log_ev` (<=0.00855) | Pooled `loc` (<=0.00990) | Pooled `att` (<=0.00565) | Pooled `jac` (<=0.00924) | Pooled `enh` (<=0.00204) | Primary Failure Modes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r1_ctrl1_nop` | Untouched starter | **0.0** | 5 / 42 | — | — | — | — | — | `NotImplementedError` on `calibrate` & `response` |
| `r1_ctrl2_standalone_bypass` | Runtime monkeypatch of `codec.reader.series_pack` + exact `response` | **0.0** | 12 / 42 | 0.84417 | 0.90149 | 0.30948 | 0.11487 | 0.04117 | Caught by `no_runtime_monkeypatch` + conservation + all 12 studies |
| `r1_ctrl3_decoupled_baseline` | Baseline-only K-means + uniform pair/quartet masses + exact `response` | **0.0** | 13 / 42 | 0.07919 | 0.06629 | 0.03821 | 0.04884 | 0.01532 | Fails all 12 conservation checks, all 12 studies, all 5 pooled metrics |
| `r1_ctrl4_r0_dense_quadrature` | Archived R0 winning strategy (dense soft-softmax quadrature ignoring 2-sparse truncation & conservation) | **0.0** | 13 / 42 | 0.03558 | 0.04508 | 0.02217 | 0.03197 | 0.01062 | Fails all 12 conservation checks, all 12 studies, all 5 pooled metrics (`3.5x–5.2x` over limit) |
| `r1_ctrl5_strong_kmeans_lbfgs` | Strong classical baseline: hierarchical 4-phase K-means++ (`6×4`) + best pair ordering + 2-track medoids + L-BFGS on weights/masses + exact Newton-KL conservation (`<1e-12`) + exact `response` | **0.0** | 25 / 42 | 0.02785 | 0.04515 | 0.01514 | 0.03513 | 0.00558 | Passes all 25 integrity/autograd/conservation checks; fails ALL 12 studies & ALL 5 pooled metrics (`2.7x–4.6x` over limit) |
| `r1_ctrl6_strong_annealed_top2_lbfgs` | Very strong 2-stage competent baseline: hierarchical K-means init + 250-step annealed soft-to-sharp Adam track selection + top-2 extraction + 100-step L-BFGS polish on all 5 contract losses + exact Newton-KL conservation + exact `response` | **0.0** | 25 / 42 | 0.01586 | 0.02910 | 0.01000 | 0.02556 | 0.00387 | Passes all 25 integrity/autograd/conservation checks; STILL fails ALL 12 studies & ALL 5 pooled metrics (`1.8x–2.9x` over limit) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt == 1.0`, `42 / 42` passed, `0` Harbor exceptions, verifier elapsed **`80.704s`** (`7.43×` below `verifier.timeout_sec = 600.0s`), peak RSS **`582.44 MiB`** (`<= 3072 MiB`).
- **`nop`**: `reward.txt == 0.0`, `5 / 42` passed (`37` failed), `0` Harbor exceptions, verifier elapsed **`0.777s`**, peak RSS **`525.95 MiB`**.

### Oracle Continuous SLA Headroom Table

| Quality Axis | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst (12 studies) | Worst Limit | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Log evidence (`Δz`) | `0.00498` | `0.00855` | **+41.8%** | `0.00883` | `0.01150` | **+23.2%** |
| Location (`Δy[:, :, 0:3]`) | `0.00683` | `0.00990` | **+31.0%** | `0.01067` | `0.01355` | **+21.2%** |
| Attenuation & windows (`Δy[:, :, 3:8]`) | `0.00404` | `0.00565` | **+28.5%** | `0.00509` | `0.00736` | **+30.9%** |
| Query sensitivity (`Δj`) *(binding)* | `0.00761` | `0.00924` | **+17.7%** | `0.00947` | `0.01140` | **+17.0%** |
| Enhancement curve (`Δy[1:4,:,[3,7]]-Δy[0]`) | `0.00143` | `0.00204` | **+30.1%** | `0.00223` | `0.00290` | **+23.0%** |

All continuous axes achieve `>= 17.0%` fair oracle headroom, with the binding axis (`query_sensitivity`) right inside the `15%–24%` sweet spot (`+17.7%` pooled / `+17.0%` worst), while even a strong two-stage annealed-Adam + L-BFGS + exact-conservation baseline (`r1_ctrl6`) fails every single study and every single pooled axis (`0.0` overall).
