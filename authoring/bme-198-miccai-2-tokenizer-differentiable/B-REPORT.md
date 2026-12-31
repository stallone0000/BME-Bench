# BME-Bench v1.0 Role B Independent Verification Report — Round 2

**Task ID:** `bme-198-miccai-2-tokenizer-differentiable` (`T11_BHI`, `neuro-signal`)  
**Status:** `ready_for_c`  
**Platform:** DGX Spark (`linux/arm64`), Docker + Harbor 0.28.0  

---

## 1. Strict Blind Pre-Check & Public Contract Audit

Before inspecting `solution/`, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited independently:

- **SHA-256 Freeze Parity:** All 10 public files matched `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks:** Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, or `environment/**`. `tests/NOTICE` preserves the upstream MIT license outside the solver view.
- **Container & Runtime Hygiene:** `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, preserves the default root user required by Harbor, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and requires zero internet access.
- **Real-BME-Systems Authenticity:** The task operates directly through authentic upstream PyTorch modules (`RelativeMultiheadAttention`, `SpatioTemporalSignificanceScoring`, `DifferentiableTokenSelection`, `DynamicMultiScalePooling`, `MultiHeadCrossAttention`) wrapped in a registered 4-phase CT compact memory & differentiable readout pipeline (`codec/reader.py`, `codec/svr.py`, `codec/tta.py`).
- **Contract Consistency & Independent Mathematical Cross-Check:**
  - Verified algebraic and reverse-autograd equivalence of the independent reference implementation (`hidden_reference.py`) against `codec/reader.py` across all 12 scored studies (`T in [8,24]`, `H,W in [28,48]` multiples of 4, `s in [1.0,5.0]`, `M=40`, `q in [-5,5]`, positive normalized gates) and all 7 adversarial autograd readout cases (`max_tol_ratio <= 7.6e-7` across forward outputs and all 5 leaf gradients `(x, questions, gates, field, masses)`).
  - Verified exact equivalence of the Round-2 enhancement dynamics (`H[p]`, `C[p]`, `B[p]` with `(a1,a2,a3)=(0.55,0.40,0.15)` and `(k1,k2,k3)=(3,5,9)`), earlier-peak tie differentiation, `relu(0)` subgradient = 0, and post-mix signed spatial dipole moments.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Preserving the frozen 12-study scored workload and `CONTRACT.md` quality limits (`PUBLIC-HANDOFF.md`), the hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/hidden_reference.py`, `tests/hidden_phantoms.py`, `tests/NOTICE`) evaluates **45 mandatory hidden checks across 12 families**:

| Family | Checks | What Is Verified |
|---|---:|---|
| `upstream_integrity` | 6 | Exact SHA-256 of `__init__.py`, `rma.py`, `reader.py` and immutable prefixes of `svr.py`, `tta.py`; clean module import; **no class shadowing below `# === Extension point ===`**; `reader.patches` parity (`<= 1e-12`); `reader.series_pack` & `reader.read` parity (`<= 1e-12`); post-run anti-monkeypatch check on all fixed operator `__code__` objects. |
| `interface_and_determinism` | 2 | Minimum-size identical-phase interface case (`T=6, H=W=16, M=1`); interleaved repeat of Study 0 after 11 other studies and scrambled Torch/NumPy RNG (`<= 1e-12` elementwise on both `field` and `masses`). |
| `differentiable_readout` | 7 | 7 adversarial cases (`min_m1`, 4-way exact saliency ties, exact `peak_hold` phase ties, extreme `±60`/`±20` logits with `M=128` and `±5` boundary queries, washout/delayed crossover, skewed priors PSD stress `M=64`, delayed-only cotangents after clearance testing `d=0` subgradient and lag retention). Checks `z, y, j`, `reader.read` parity, `j[:,:4,:4]` symmetry (`<= 1e-10`) & PSD (`min_eig >= -1e-10`), input preservation, and all 5 leaf gradients (`<= 2e-9 + 2e-8*|ref|`). |
| `conservation` | 12 | All 16 exact equalities (`<= 2e-8`) on every scored study using fine block probabilities `b` alone before gate/peak updates: 3 baseline spatial coordinates, 4 phase attenuations, and 9 post-mix signed spatial dipoles. |
| `regime_hypervascular_hcc_washout` | 2 | 2 studies (`v0`, `v1`): arterial hypervascular HCC washout + cyst; checks all 5 worst limits + arterial `tta.response` forward parity & PSD under `torch.no_grad()`. |
| `regime_delayed_fibrotic_crossover` | 2 | 2 studies: adjacent progressive delayed-enhancing fibrotic mass + arterial washout shunt. |
| `regime_multiscale_gate_skew` | 2 | 2 studies: lung base + effusion + dome lesion with pair/quartet-skewed gates. |
| `regime_high_contrast_calc_metal` | 2 | 2 studies: calcified plaque (1150 HU), clipped surgical metal (1850 HU -> 1500 HU), bowel gas (-940 HU), aneurysm. |
| `regime_anisotropic_slice_spacing` | 2 | 2 studies: thin-slice long stack (`T=24, s=1.0 mm, P=1536`) and thick-slice wide FOV (`T=8, H=44, W=48, s=5.0 mm`). |
| `regime_low_snr_renal_excretory` | 2 | 2 studies: high noise (`σ=22 HU`), delayed collecting-system excretory peak (`p=3`) + hypervascular RCC (`p=1`). |
| `pooled_quality` | 5 | Arithmetic mean of the 12 study RMS errors for all 5 contracted metric groups (`log_evidence`, `location`, `attenuation_windows`, `query_sensitivity`, `enhancement_curve`). |
| `resource_budget` | 1 | Peak process RSS `<= 3072 MiB` (`3 GiB`). |

Hardening added in Round 2 verification:
- Inner `timeout -k 3 580` in `tests/test.sh` (20s safety margin before Harbor's 600s verifier timeout) guaranteeing clean `0.0` reward and `results.json` on hanging candidates.
- Anti-shadowing check (`no_class_shadowing`) verifying upstream operator classes in `svr.py` and `tta.py` originate strictly above `# === Extension point ===`.
- Direct `reader.series_pack` + `reader.read` parity check (`reader_pack_read_parity`) against independent references.

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Both native Harbor baselines ran with `0` exceptions:

- **Harbor `nop`:** `reward = 0.0` (`7/45` passed, `0.14s` verify, `14s` total job runtime).
- **Harbor `oracle`:** `reward = 1.0` (`45/45` passed, **`59.98s` verify** vs `600.0s` timeout = `10.0×` margin, `74s` total job runtime, **`583.0 MiB` peak RSS** vs `3072 MiB` limit).
  - Max conservation error across 12 studies × 16 equalities: `8.810e-13` (limit `2.0e-8`).
  - Max readout/autograd tolerance ratio across 7 cases × 8 tensors: `8.313e-07` (limit `1.0`).
  - Interleaved repeat error: `0.0` on both `field` and `masses` (limit `1.0e-12`).

| Metric Group | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst | Worst Limit | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `log_evidence` (`Δz`) | 0.00478 | 0.00578 | **+17.3%** | 0.00555 | 0.00668 | **+17.0%** |
| `location` (`Δy[:,0:3]`) | 0.00606 | 0.00744 | **+18.5%** | 0.00675 | 0.00860 | **+21.6%** |
| `attenuation_windows` (`Δy[:,3:8]`) | 0.00392 | 0.00484 | **+19.0%** | 0.00450 | 0.00557 | **+19.1%** |
| `query_sensitivity` (`Δj`) | 0.00628 | 0.00770 | **+18.4%** | 0.00718 | 0.00890 | **+19.3%** |
| `enhancement_curve` (`Δy[p]-Δy[0]`) | 0.00183 | 0.00228 | **+19.6%** | 0.00197 | 0.00259 | **+23.9%** |

Every single continuous SLA (all 5 pooled + all 5 worst limits) lies cleanly in the **`+17.0%` to `+23.9%`** fair headroom sweet spot (`>= 15%`).

---

## 4. Independent Wrong-Control Discrimination Matrix

Six independent wrong controls (stored privately in `authoring/.../b-controls/r2/`) were evaluated in Docker under `--cpus=2` against the frozen hidden verifier. **All 6 failed with `reward = 0.0`**:

| Control | Description | Reward | Pass / Total | Time | Failed Families & Key Metrics |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 7 / 45 | 1.9s | Fails interface, readout (0/7), conservation (0/12), all 6 regimes (0/12), pooled (0/5). |
| `ctrl2_standalone_bypass` | Exact `tta.response` + shadows `DifferentiableTokenSelection` below marker + monkeypatches `reader.series_pack` | **0.0** | 6 / 45 | 2.2s | Caught by `upstream_integrity` (3/6: `no_class_shadowing`, `reader_pack_read_parity`, `no_runtime_monkeypatch`), readout (0/7), conservation (0/12), all 6 regimes, pooled (0/5). |
| `ctrl3_decoupled_kmeans_static` | Exact `tta.response` + baseline k-means + static pair/quartet masses + 7-mean conservation (ignores dipoles & kinetics) | **0.0** | 16 / 45 | 2.4s | Passes integrity (6/6), interface (2/2), readout (7/7), RSS (1/1); fails conservation (0/12), all 6 regimes (0/12), pooled (0/5): `Δz=0.0881`, `loc=0.0718`, `att=0.0337`, `j=0.0434`, `enh=0.0093`. |
| `ctrl4_r1_winner` (default 2-thread BLAS) | Archived Round-1 winning submission (`a-controls/r1_winner/codec`) unmodified | **0.0** | 0 / 1 | 581.1s | Cleanly caught by `timeout 580` due to unthrottled 2-thread BLAS contention (`reward=0.0`, `rc=0`). |
| `ctrl4_r1_winner_blas1` (1-thread BLAS replay) | Archived Round-1 winning submission replayed with `OPENBLAS_NUM_THREADS=1` to inspect exact Round-2 scores | **0.0** | 30 / 45 | 452.6s | Fails **4 distinct families**: `conservation` (0/12, misses post-mix signed dipoles) + 3 clinical regimes (`hypervascular_hcc_washout` 1/2, `delayed_fibrotic_crossover` 1/2, `multiscale_gate_skew` 1/2) on `enhancement_curve` (`worst=0.00330 > 0.00259`). |
| `ctrl5_strong_competent_r2` | Competent Round-2 solver: exact `tta.response`, hierarchical 6×4 k-means++ on 4-phase kinetics, Adam+L-BFGS on mix weights & masses, damped-Newton 16-equality projection on `m_fine` | **0.0** | 16 / 45 | 58.7s | Passes integrity, interface, readout (7/7), RSS; fails conservation (0/12: fixed k-means 2-track support infeasible for 16-moment polytope via `m_fine` alone), all 6 regimes (0/12), pooled (0/5): `Δz=0.0607`, `loc=0.0629`, `att=0.0344`, `j=0.0354`, `enh=0.0091`. |
| `ctrl6_strong_conserved_r2` | Stronger competent Round-2 solver: exact `tta.response`, 4-phase k-means++ with dyadic pairing, top-8 -> top-2 progressive L-BFGS on all 5 contracted losses, **exact Gauss-Newton 16-equality manifold projection on `(w, m_fine)`**, pair/quartet L-BFGS refinement | **0.0** | 26 / 45 | 15.9s | Passes integrity (6/6), interface (2/2), readout (7/7), RSS (1/1), **conservation (10/12)**; still decisively fails **all 6 clinical regimes (0/2 each)** and **all 5 pooled quality groups (0/5)**: `Δz=0.02668/0.00578`, `loc=0.03854/0.00744`, `att=0.01391/0.00484`, `j=0.02405/0.00770`, `enh=0.00382/0.00228`. |

---

## 5. Verdict

The task passes every Role B audit criterion:
1. Authentic biomedical imaging systems task with zero anonymity/provenance leaks.
2. Independent hidden verifier (`45` checks across `12` families, including 6 clinical CT regimes, 7 adversarial reverse-autograd readout cases, 16-equality post-mix conservation, anti-shadowing & anti-monkeypatch integrity, determinism, and 3 GiB RSS budget).
3. Native Harbor `oracle = 1.0` (`59.98s`, `17.0%–23.9%` fair headroom across all 10 continuous SLAs) and `nop = 0.0` with `0` exceptions.
4. All 6 wrong controls—including the archived Round-1 winning submission (`ctrl4_r1_winner` / `ctrl4_r1_winner_blas1`) and two strong Round-2 competent baselines (`ctrl5_strong_competent_r2`, `ctrl6_strong_conserved_r2`)—score `0.0` across multiple distinct hidden families.

**Ready for Role C (`ready_for_c`).**
