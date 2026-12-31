# Role B Blind Independent Verifier Report (`bme-326-miccai-heterogeneity-adaptive-diff`)

## 1. Blind Pre-Check & Authenticity Audit
Before inspecting `solution/` or any non-public Role A material, all 9 public files listed in `PUBLIC-HANDOFF.md` (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/diffusion.py`, `environment/interface.py`, `environment/runner.py`, `environment/smoke.py`) were audited:
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified clean via regex scan and manual review. Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in public files. All 9 SHA-256 checksums match `PUBLIC-HANDOFF.md`.
- **Docker & Base Image Compliance**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64` with default root user, CPU thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and `NVIDIA_VISIBLE_DEVICES=void` for offline CPU execution (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: Confirmed genuine coupled biomedical inverse problem built directly on the upstream `PETNoiseModulator`, I2SB `Diffusion.q_sample` Gaussian-product Schrödinger bridge, and `MedicalRunner.compute_pred_x0` residual endpoint conversion. No ambiguity, contradiction, or undocumented tie-break was found in `CONTRACT.md`.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented strictly from `CONTRACT.md` inside `tasks/bme-326-miccai-heterogeneity-adaptive-diff/tests/`:
- `test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), creates `/logs/verifier`, cleans temporary directories via `trap cleanup EXIT`, sets 2-thread CPU hygiene, invokes `verify_bme326.py`, and guarantees valid `results.json` and `reward.txt` (`1.0` iff 26/26 mandatory checks pass, else `0.0`) even on candidate crashes.
- `starter_ref.json`: Clean reference source snapshot of starter `diffusion.py`, `runner.py`, and `interface.py` captured directly from `environment/`.
- `verify_bme326.py`: Generates fresh deterministic phantoms strictly honoring every physical operator in `CONTRACT.md` (unit-sum separable discrete Gaussian kernels truncated at `floor(4*sigma + 0.5)`, zero-padded MR PSF `sigma = 0.72` without renormalization, half-sample reflection for PET blur and correlated random texture fields, bilinear PET translation with zero padding and positive-index convention, Rician magnitude formation with smooth offset+gradient+quadratic+residual log receive gain, Poisson PET noise with protocol-common exposure in `[30, 120]`, exact frozen `modulation(pet, region, organs)` scale on observed PET, and exact `Diffusion.q_sample` with measured `x1`).

### 9 Hidden Verification Families (26 Total Mandatory Cases)
1. **`ast_and_contract_integrity` (4 cases)**: Exact AST check on `interface.py`; edit-boundary AST checks on `diffusion.py` (outside `Diffusion.correct_source`) and `runner.py` (outside `MedicalRunner.predict`) with stub-replacement verification; anti-bypass call trace confirming `interface.reconstruct -> Diffusion.correct_source -> MedicalRunner.predict -> MedicalRunner.compute_pred_x0` plus stage-coupling perturbation check proving `predict` consumes Stage 1's `clean` output.
2. **`invariants_determinism_and_edge_cases` (4 cases)**: `smoke.py` execution; input tensor immutability and output dtype/device/shape/finiteness/range/exterior-zero invariants (`<= 1e-5`); interleaved determinism & statelessness (`A -> B -> A` with `max_diff <= 1e-6`); boundary stress test (`step = 70` & `105`, `sigma = 0.015` & `0.032`, `organs = 0`, high coil gain `x1 > 1.3`, disconnected 2-component thighs).
3. **`abdominal_and_high_snr_baseline` (2 protocols, 96 slices)**: `p00_abdomen_baseline` (region 3) and `p01_thorax_high_snr_bias` (region 2, low `sigma in [0.015, 0.019]` amplifying coil-bias error).
4. **`severe_coil_and_rician_noise` (2 protocols, 96 slices)**: `p02_pelvis_severe_coil_neg_offset` (region 4, negative log-gain offset, strong gradient/quadratic, `sigma in [0.026, 0.032]`) and `p03_abdomen_severe_coil_high_gain` (region 3, positive gain offset pushing `x1 > 1.25`).
5. **`large_pet_misregistration_and_blur` (2 protocols, 96 slices)**: `p04_thorax_large_pet_shift_pos_neg` (shift `(+1.55, -1.15)`, PET blur `2.3`) and `p05_pelvis_large_pet_shift_low_exp` (shift `(-1.20, +1.55)`, PET blur `2.5`, exposure `40`).
6. **`late_step_high_bridge_noise` (2 protocols, 96 slices)**: `p06_headneck_late_step` (region 1, `step in [82, 102]`) and `p07_abdomen_late_step_low_exp` (region 3, `step in [80, 102]`, exposure `35`).
7. **`high_ambiguity_lesion_vs_physio_hotspots` (2 protocols, 96 slices)**: `p08_headneck_dense_hotspots_weak_t1` (3–4 physiologic hotspots/slice, lesion T1 close to muscle/parenchyma) and `p09_thorax_adjacent_lesion_physio` (closely spaced foci `9.5 px`, high physiologic uptake `0.95–1.22x` lesion uptake).
8. **`disconnected_thighs_and_sparse_classes` (2 protocols, 96 slices)**: `p10_thighs_disconnected_sparse` and `p11_thighs_disconnected_hard` (region 5, two disconnected body components, missing solid parenchyma `organs[:, 0] = 0`).
9. **`aggregate_mean_slas_and_resources` (6 cases)**: Unweighted arithmetic mean across all 12 protocols for all 5 metrics (`source <= 0.458`, `t2 <= 0.00152`, `interface <= 0.00190`, `lesion <= 0.077`, `physio <= 0.0377`) plus peak RSS memory budget (`<= 3072 MiB`).

## 3. Wrong-Control Discrimination Matrix
All four independent wrong controls (stored privately in `authoring/bme-326-miccai-heterogeneity-adaptive-diff/b-controls/`) were run in isolated `--rm --cpus=2` containers against the frozen `/tests/test.sh`:

| Control | Reward | Pass / Total | Source Mean (lim 0.458) | T2 Mean (lim 0.00152) | Interface Mean (lim 0.00190) | Lesion Mean (lim 0.077) | Physio Mean (lim 0.0377) | Failure Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nop` | `0.0` | `2 / 26` | N/A | N/A | N/A | N/A | N/A | Stubs not replaced (`NotImplementedError`) |
| `standalone_bypass` | `0.0` | `5 / 26` | `11.6648` | `0.02790` | `0.04123` | `0.1982` | `0.1942` | Fails all 4 AST/anti-bypass checks + all 12 protocols + all 5 means |
| `decoupled_naive_pet` | `0.0` | `9 / 26` | `9.2211` | `0.01526` | `0.01899` | `0.1356` | `0.2598` | Passes AST/invariants; fails all 12 protocols & all 5 means (severe physiologic hotspot corruption) |
| `strong_competent_baseline` | `0.0` | `10 / 26` | `0.5297` (**FAIL**) | `0.001567` (**FAIL**) | `0.002870` (**FAIL**) | `0.1094` (**FAIL**) | `0.0204` (PASS) | Passes AST/invariants/physio; fails 4/5 competing axes across all 6 clinical regimes (7/9 families fail) |

Note on `strong_competent_baseline`: Implements boundary-calibrated Cauchy-weighted quadratic log receive field estimation, Rician debiasing, 5×5 range-weighted bilateral filtering, variance-weighted T1/`xt`/PET-outlier-capped Bayesian posteriors, 4-step iterated Potts spatial smoothing, exact `0.72` MR PSF projection, and Wiener blending. It cleanly passes AST/invariants and physiologic hotspot specificity (`0.0204`), but fails 4 competing axes (`source`, `t2`, `interface`, `lesion`) decisively.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
Executed via native `harbor run -e docker` (0 exceptions on both runs):
- **Harbor `oracle`**: `reward = 1.0` (`26 / 26` pass, `0` fail), verifier runtime `16.456 s` (total job `31 s`), peak RSS `701.18 MiB` (`<= 3072 MiB`), `verifier.timeout_sec = 600 s` = `36.5x` oracle verify time (`>= 4x` requirement).
- **Harbor `nop`**: `reward = 0.0` (`2 / 26` pass, `24` fail), verifier runtime `18.481 s` (total job `40 s`), peak RSS `699.77 MiB`.

### Oracle Quantitative SLA & Headroom Table
| Metric | Oracle Mean | Mean Limit | Mean Headroom | Oracle Peak Protocol | Indiv Limit | Indiv Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Corrected source | `0.341590` | `0.458000` | `+25.42%` | `0.430293` | `0.530000` | `+18.81%` |
| T2 fidelity | `0.001212` | `0.001520` | `+20.29%` | `0.001395` | `0.001800` | `+22.50%` |
| Interface detail | `0.001548` | `0.001900` | `+18.54%` | `0.001754` | `0.002130` | `+17.64%` |
| Lesion MAE | `0.062867` | `0.077000` | `+18.35%` | `0.077010` | `0.113800` | `+32.33%` |
| Physiologic hotspot MAE | `0.027633` | `0.037700` | `+26.70%` | `0.035560` | `0.043400` | `+18.06%` |

Every continuous gate (all 5 aggregate means and all 5 worst-case individual protocols) passes with **`>= 17.64%` fair oracle headroom**.

## 5. Hygiene & Verdict
- Manual verify image `bmebench-b-bme-326-miccai-heterogeneity-adaptive-diff:verify` removed; zero stray containers remain.
- No private control scripts or logs were placed inside `tasks/bme-326-miccai-heterogeneity-adaptive-diff/`.
- **Verdict**: `ready_for_c`.
