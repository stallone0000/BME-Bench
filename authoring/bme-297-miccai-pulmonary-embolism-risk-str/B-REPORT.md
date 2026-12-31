# Role B Blind Independent Grader & Verification Report

- **Task ID**: `bme-297-miccai-pulmonary-embolism-risk-str`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 CPUs, 4096 MB container / 3 GiB working memory budget)
- **Status**: `ready_for_c`

---

## 1. Pre-Check & Real-BME-Systems Authenticity Audit
Audited exclusively agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to designing or writing the hidden verifier:
- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs in any agent-visible file. All SHA-256 digests match `PUBLIC-HANDOFF.md`.
- **Docker Hygiene**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, pins CPU thread counts (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and disables bytecode writes.
- **Real-BME-Systems Authenticity**: Authentic coupled pulmonary CT angiography (CTPA) vascular-graph inverse problem integrated directly into the upstream vascular graph modules (`vn_g.networkx_line_graph`, `vn_g.Fusion`, `scores.qanadli`, `scores.mastora`, `pipeline.py`). Requires coherent 6-block rigid axial motion registration (`vn_g.register`) coupled with two-pass pre-blur transverse clot occupancy deconvolution (`scores.recover`) under bolus drift, pass-specific transient contrast mixing, axial PSF blur, radius boundary/calibration errors, signed streaks, and missing stations.
- **Contract Consistency**: `CONTRACT.md` specifies exact coordinates, shift conventions, 6-block rigidity, discrete Gaussian PSF truncation (`floor(4*sigma + 0.5)`, nearest-end continuation), Qanadli/Mastora/volume definitions, and 12-regime + pooled ceilings without contradictions or undocumented traps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-297-miccai-pulmonary-embolism-risk-str/tests/`)
No separate `tests/Dockerfile` is used; Harbor 0.28.0 mounts `tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh`:
- `tests/test.sh`: Creates `/logs/verifier`, cleans up temp directories via `trap cleanup EXIT`, runs `/tests/run_verifier.py`, and guarantees valid `results.json` and `reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
- `tests/ref_checks.py`: Enforces byte-for-byte integrity of `pipeline.py` and the fixed prefixes of `vn_g.py` and `scores.py` up to `# EXTEND BELOW\n`, AST-normalized rejection of unchanged starter stubs, pre/post runtime bytecode verification (`dont_inherit=True`) detecting monkey-patching of `pipeline.*`, `vn_g.Fusion.forward`, `vn_g.networkx_line_graph`, `scores.qanadli`, `scores.mastora`, and `scores.DEGREE_THRESHOLDS`, plus an independent reference implementation of `(Q, C, P, G)`.
- `tests/eval_worker.py`: Runs inside a fresh isolated Python subprocess (`PYTHONPATH=/workspace:/tests`), checks input immutability, determinism and invocation-order independence, random row-permutation equivariance, boundary-of-envelope trees (`E=23/spacing=0.6/psf=0.68`, `E=33/spacing=1.2/psf=1.80`, all-patent tree, complete-occlusion tree, 85%-NaN single-vessel rigidity check), per-tree 6-block rigidity and feasible volume bounds, all 12 hidden regimes (`12 × 448 = 5,376` unseen synthetic trees), and peak RSS `<= 3 GiB`.
- `tests/generator.py`: Deterministic independent `PCG64` (`SeedSequence([20260297, r])`) synthetic paired-CTPA phantom generator implementing all 12 distinct adversarial clinical/physical regimes strictly within the `CONTRACT.md` envelope:

| Regime | Name | Primary Stress / Clinical-Physical Characteristics |
|---|---|---|
| 1 | `nominal_baseline` | Clean dual-pass bolus, mild blur (`0.74–1.00`), mild noise/drift/mixing |
| 2 | `low_bolus_low_snr` | Weak contrast bolus (`155–250 HU`) + elevated Gaussian noise (`11.5–17.5 HU`) |
| 3 | `blood_error_and_drift` | Strong regional blood-estimate error (`std 5.5%`) + longitudinal drift (`±6%`) |
| 4 | `poor_boundary_quality` | Delayed radius calibration shift up to `±5%` + elevated smooth/white boundary noise |
| 5 | `high_tissue_involvement` | High multi-level clot burden (lobar/segmental prevalence `36%`, proximal `19%`) |
| 6 | `large_differential_motion` | Large respiratory offsets (`±2..±3` in 80% of blocks) with differential inter-block signs |
| 7 | `severe_psf_blur` | Heavy dual-pass axial Gaussian blur (`sigma = 1.32–1.80` stations) |
| 8 | `compact_steep_lesions` | Short compact lesions (`2–8` stations), steeper shoulders, complete occlusions |
| 9 | `asymmetric_resolution_snr` | Sharp pass 0 (`0.70–0.98`) vs heavily blurred noisy pass 1 (`1.40–1.80`) |
| 10 | `combined_blur_burden_drift` | Simultaneous heavy blur (`1.10–1.60`), elevated burden, drift, motion, and missingness |
| 11 | `missingness_and_streaks` | Elevated sporadic NaNs (`7.5%`) + large signed streaks (`5–9 sigma`, `2.2%`) |
| 12 | `heavy_transient_mixing` | Frequent strong pass-specific transient mixing (`45%` single-pass, `3.5%` dual-pass up to `80%`) |

**Total Mandatory Hidden Checks**: **97** across **17 families** (`integrity`: 7, `runtime`: 1, `contract_invariants`: 10, `resource_budget`: 1, `regime_01..12`: 12 × 6 = 72, `pooled`: 6).

---

## 3. Independent Wrong-Control Discrimination Matrix (Full 5,376-Tree Frozen Verifier)
All 5 private wrong controls (stored in `authoring/.../b-controls/`, never inside `tasks/`) were executed inside fresh CPU-throttled (`--cpus=2 --network=none`) containers via `/tests/test.sh`:

| Control | Description | Reward | Checks Passed | Failed Families | Pooled Metrics (`D / U / S / V / I / B`) | Failure Mode |
|---|---|---:|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter stubs | **0.0** | 3 / 6 | 2 (`integrity`, `runtime`) | n/a | Rejected by AST unchanged-stub check |
| `ctrl2_bypass` | Preserves prefixes byte-for-byte, monkey-patches `vn_g.Fusion` & `scores.qanadli` below marker | **0.0** | 6 / 87 | 15 (`integrity` + scoring) | n/a | Caught immediately by `anti_monkey_patch_pre` |
| `ctrl3_decoupled_naive` | 6-block HU L2 registration + naive 2-pass average using supplied `blood` | **0.0** | 32 / 97 | 13 / 13 scoring families | `1.067 / 0.00252 / 0.02713 / 0.639 / 0.1392 / 0.0294` | Fails 65/78 metrics (5/6 pooled axes: `D, S, V, I, B`) |
| `ctrl4_strong_competent` | Bug-free classical solver: 6-block Huber HU + detrended log-radius registration, IRLS baseline/drift, 2-pass mixing & streak rejection, NNLS smoothness+L1 deconv + CC cleanup | **0.0** | 57 / 97 | 13 / 13 scoring families | `0.167 / 0.00602 / 0.00062 / 0.0718 / 0.0572 / 0.0128` | Passes all integrity/invariants; fails 40/78 metrics (5/6 pooled axes: `D, U, S, I, B`) |
| `ctrl5_strong_tv_deconv` | Near-exact registration (`D=0.011`) + PSF-equalized mixing detection + IRLS drift + FISTA convex TV+L1 non-negative deconvolution + CC cleanup | **0.0** | 56 / 97 | 13 / 13 scoring families | `0.0113 / 0.00912 / 0.00017 / 0.1496 / 0.0590 / 0.0123` | Passes `D` & `S` everywhere; fails 41/78 metrics (4/6 pooled axes: `U, V, I, B`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt == 1.0`, `97/97` checks passed, `0` exceptions, verifier runtime **`77.1 s`** (`7.8×` below `verifier.timeout_sec = 600 s`), peak RSS **`551.02 MiB`** (budget `3072 MiB`).
- **Harbor `nop`**: `reward.txt == 0.0`, `3/6` checks passed, `0` exceptions, total runtime `24 s`.

### Oracle Per-Regime & Pooled Headroom Table

| Group | D (hr%) | U (hr%) | S (hr%) | V (hr%) | I (hr%) | B (hr%) |
|---|---|---|---|---|---|---|
| G01 `nominal_baseline` | `0.00275` (+99.0%) | `0.00124` (+77.6%) | `0.00013` (+81.4%) | `0.01654` (+90.8%) | `0.01201` (+47.8%) | `0.00205` (+38.5%) |
| G02 `low_bolus_low_snr` | `0.00481` (+98.3%) | `0.00267` (+51.8%) | `0.00022` (+68.3%) | `0.04426` (+75.4%) | `0.02020` (+34.8%) | `0.00352` (+39.0%) |
| G03 `blood_error_and_drift` | `0.00479` (+98.3%) | `0.00179` (+67.7%) | `0.00018` (+74.2%) | `0.02360` (+86.9%) | `0.01474` (+47.4%) | `0.00271` (+40.4%) |
| G04 `poor_boundary_quality` | `0.02669` (+90.6%) | `0.00162` (+70.7%) | `0.00017` (+75.4%) | `0.02088` (+88.4%) | `0.01612` (+35.5%) | `0.00265` (+35.7%) |
| G05 `high_tissue_involvement` | `0.00420` (+98.5%) | `0.00309` (+44.1%) | `0.00023` (+67.5%) | `0.03240` (+82.0%) | `0.02161` (+30.3%) | `0.00472` (+36.5%) |
| G06 `large_differential_motion` | `0.00319` (+98.9%) | `0.00153` (+72.4%) | `0.00019` (+72.6%) | `0.02047` (+88.6%) | `0.01372` (+51.0%) | `0.00267` (+29.7%) |
| G07 `severe_psf_blur` | `0.00345` (+98.8%) | `0.00276` (+50.1%) | `0.00026` (+62.8%) | `0.04053` (+77.5%) | `0.02496` (**+21.5%**) | `0.00423` (+41.8%) |
| G08 `compact_steep_lesions` | `0.00302` (+98.9%) | `0.00173` (+68.8%) | `0.00025` (+64.8%) | `0.02276` (+87.4%) | `0.02100` (+25.0%) | `0.00349` (+33.7%) |
| G09 `asymmetric_resolution_snr` | `0.00481` (+98.3%) | `0.00278` (+49.8%) | `0.00014` (+79.8%) | `0.04587` (+74.5%) | `0.02147` (+26.0%) | `0.00392` (+32.6%) |
| G10 `combined_blur_burden_drift` | `0.00539` (+98.1%) | `0.00324` (+41.4%) | `0.00035` (+49.8%) | `0.05157` (+71.3%) | `0.02531` (+26.6%) | `0.00491` (+35.5%) |
| G11 `missingness_and_streaks` | `0.00359` (+98.7%) | `0.00232` (+58.0%) | `0.00028` (+61.0%) | `0.03606` (+80.0%) | `0.02059` (+23.7%) | `0.00338` (+28.3%) |
| G12 `heavy_transient_mixing` | `0.00756` (+97.3%) | `0.00244` (+55.9%) | `0.00040` (+43.1%) | `0.03522` (+80.4%) | `0.02406` (+31.3%) | `0.00385` (+32.7%) |
| **Pooled** | **`0.00619` (+94.5%)** | **`0.00227` (+36.0%)** | **`0.00023` (+49.1%)** | **`0.03251` (+65.6%)** | **`0.01965` (+22.6%)** | **`0.00351` (+34.9%)** |

- Minimum headroom across all 78 continuous SLA checks: **`+21.5%`** (`G07_I`).
- Binding pooled axis headroom: **`+22.6%`** (`pooled_I`, inside the `15%–24%` sweet spot).
- Temporary verification Docker image `bmebench-b-bme-297-miccai-pulmonary-embolism-risk-str:verify` removed; zero orphaned containers remain.
