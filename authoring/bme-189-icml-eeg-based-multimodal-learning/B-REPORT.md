# Role B Blind Independent Verifier Report — `bme-189-icml-eeg-based-multimodal-learning`

## 1. Pre-Check & Authenticity Audit
- **Blind Independence**: All hidden tests, generators, exact math, and wrong controls were designed, implemented, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero matches for paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. The upstream CBCR non-commercial license is preserved verbatim.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image with default root user and 2-thread BLAS/OpenMP/PyTorch limits. Manual verification image `bmebench-b-bme-189-icml-eeg-based-multimodal-learning:verify` was removed after control testing; zero orphaned containers remain.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream execution through `nets.HMultimodalNet.HMultimodalNet`, `HyperbolicFusionModule`, `CurvatureAwareCrossAttention`, `CustomLorentz`, `EEGEncoder`, and `LorentzMLR`. Repairing the intrinsic Riemannian Fréchet mean (`CustomLorentz.mid_point`) and negative squared geodesic similarity (`CurvatureAwareCrossAttention.similarity`) restores calibrated hyperbolic multimodal fusion, while `HMultimodalNet.recover` requires coupled exact Bayesian HSMM-HMM smoothing plus temporally coherent joint multi-objective two-track decoding.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically self-consistent across acquisition law, hyperbolic calibration tolerances, and all 12 pooled/per-regime loss ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Files in `tasks/bme-189-icml-eeg-based-multimodal-learning/tests/`:
- `test.sh` (executable): Enforces 2-thread CPU settings, creates `/logs/verifier`, manages isolated `TMPDIR` cleanup via `trap cleanup EXIT`, invokes `verify.py`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash.
- `regimes.py`: Deterministic generator for 12 distinct hidden biomedical polysomnography & telemetry regimes (`B` up to `192`, `T` up to `48`, all with missing samples and positive normalizers) plus an adversarial boundary mini-regime (`mask == 0` full-record blackout + extreme delays `1` and `99`) and starter integrity/AST hashes.
- `exact_oracle_math.py`: Independent exact Lorentzian Fréchet mean (Majorization-Minimization / IRLS converged to `<1e-13`), exact geodesic similarity, exact coupled HSMM-HMM forward-backward edge posterior smoother (verified to `<1e-13` against brute-force enumeration), and exact `CONTRACT.md` 6-metric scorer.
- `verify.py`: Runs **10 verification families (48 hidden checks)** freshly inside the container on CPU `float64` with `torch.set_num_threads(2)`, `torch.use_deterministic_algorithms(True)`, and `torch.set_grad_enabled(False)`.

### Verification Families (10 Families, 48 Total Checks)
| Family | Checks | Scope & Adversarial Invariants |
|---|---:|---|
| `F0_contract_ast_and_anti_bypass` | 11 | SHA-256 verification of all 7 untouched starter files; canonical stripped-AST verification of `lib/lorentz/manifold.py` and `nets/HMultimodalNet.py` (only the 3 editable method bodies may change); runtime call-count instrumentation proving `HMultimodalNet.forward` genuinely invokes `CurvatureAwareCrossAttention.similarity` (`>=4`) and `CustomLorentz.mid_point` (`>=19`). |
| `F1_hyperbolic_geometry_invariants` | 14 | Direct adversarial unit tests of `similarity` (coincident endpoints, floating-point roundoff past `-k`, multi-curvature exactness) and `mid_point` (`P=2,3`, `w=None` and `w=(N,1,P)`, scale invariance across `1e-6..1e5`, boundary zero weights, coincident inputs, large hyperbolic spread diverging from Lorentz centroid, `eps` invariance, Riemannian gradient `<1e-6`, hyperboloid residual `<1e-8`); full 12-regime calibration bank validation (`max abs err <= 2e-6`, finiteness, `A >= 0`, row sums within `1e-9`, diagonal `<= 1e-9`, `Z[:,0] > 0`, squared residual `< 1e-7`). |
| `F2_behavioral_invariance_and_edge_cases` | 4 | Bit-for-bit SHA-256 read-only verification of `case` and `bank` arguments; adversarial edge-case mini-regime (`mask == 0` full-blackout records, boundary delays `1` & `99`); deterministic repeatability across fresh model instances; batch permutation equivariance proving zero cross-record state leakage. |
| `F3_nocturnal_architecture_and_fragmentation` | 2 | `R01_nocturnal_architecture` (`B=128, T=32`) & `R02_microstate_fragmentation` (`B=128, T=32`, short dwells, high renewal entropy). |
| `F4_dropout_and_telemetry_blackout` | 2 | `R03_asymmetric_lead_dropout` (`B=144, T=32`, heavy lead loss) & `R04_telemetry_blackout` (`B=144, T=36`, high `mask == 0` blackout probability). |
| `F5_crosstalk_and_impedance_shift` | 2 | `R05_ocular_myogenic_crosstalk` (`B=128, T=32`, severe EOG/EMG bleed into EEG) & `R06_impedance_polarity_shift` (`B=128, T=36`, hardware contact polarity inversion + gain spread). |
| `F6_extreme_delay_and_multirate_skew` | 2 | `R07_extreme_boundary_delays` (`B=128, T=32`, delays `1..99` splitting motif boundaries asymmetrically) & `R08_staggered_multirate_skew` (`B=144, T=36`, state-dependent delay jumps). |
| `F7_colored_covariance_and_gain_drift` | 2 | `R09_colored_hum_crosscorr` (`B=128, T=32`, strong AR(1) temporal + cross-lead + line-hum 300x300 covariance) & `R10_low_snr_gain_drift` (`B=144, T=36`, wide exogenous gain swings `0.55..1.65`). |
| `F8_curvature_heterogeneity_and_full_envelope` | 2 | `R11_anisotropic_curvature` (`B=160, T=40`, curvature `[0.28, 1.35, 4.20]`) & `R12_high_curvature_full_envelope` (`B=192, T=48`, curvature `[2.1, 3.6, 5.2]`, full contract envelope). |
| `F9_pooled_sla_and_resource_budget` | 7 | All 6 unweighted pooled ceilings across the 12 regimes + peak RSS memory check (`VmHWM <= 3072 MiB`). |

---

## 3. Independent Discrimination Control Matrix

All controls were executed in fresh `--rm --cpus=2` containers directly against `/tests/test.sh` (private control scripts stored under `authoring/.../b-controls/`).

| Control | Description | Pass / Total | Failed Families | Reward | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `nop` | Untouched starter workspace | 12 / 45 | 9 | **0.0** | Fails `F1` geometry/banks, `F2` (`NotImplementedError`), all regimes `F3..F8`, `F9` |
| `standalone_bypass` | Compilable bypass replacing `HMultimodalNet.forward` & zero tracks | 14 / 48 | 9 | **0.0** | Caught by `F0` AST & anti-bypass call counts (`0` calls), `F1` banks, all regimes `F3..F8`, `F9` |
| `decoupled_static` | Repaired geometry + full 2-track DP, but diagonal `cov` & memoryless Markov microstates | 31 / 48 | 7 | **0.0** | Fails all 12 regimes + 5 pooled SLAs (`gap=0.0745`, `change=0.0452`, `routing=0.1449`, `latent=0.1299`, `readout=0.1247`) |
| `single_track` | Repaired geometry + exact HSMM-HMM FB + optimal 6-loss single track duplicated | 31 / 48 | 7 | **0.0** | Fails all 12 regimes + 5 pooled SLAs (`gap=0.0720`, `change=0.0405`, `routing=0.1011`, `latent=0.0721`, `readout=0.0701`) |
| `wave_only` | **Strong competent baseline**: repaired geometry + exact HSMM-HMM FB + exact 2-track Wave+Gap decoder | 41 / 48 | 4 | **0.0** | Fails 5 regimes (`R07, R08, R09, R11, R12`) + `pooled_change=0.02055 > 0.0185`, `pooled_readout=0.03307 > 0.0309`, `max_latent=0.04671 > 0.0446` |
| `greedy` | **Strong competent baseline**: repaired geometry + exact HSMM-HMM FB + myopic step-by-step 6-loss 2-track decoder | 39 / 48 | 5 | **0.0** | Fails 5 regimes (`R02, R07, R08, R09, R11`) + 4 pooled SLAs (`change=0.0219`, `routing=0.0666`, `latent=0.0363`, `readout=0.0339`) |
| `reference` (Role B) | Independent Role B repaired geometry + exact FB + joint 6-loss 2-track DP (`beam_k=10`) | 48 / 48 | 0 | **1.0** | Passes all 48 checks (`93.98s`, `1826.75 MiB`, min headroom `16.6%`) |

Every single one of the **6 wrong controls** (including 4 distinct strong-competent / partial implementations) scored `0.0` while failing `>= 4` distinct hidden families.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed cleanly against the final 4-file `tests/` directory:
- **Harbor `oracle`**: `reward = 1.0`, **48/48 pass**, **0 exceptions**, `oracle_verify_sec = 106.57s` (`candidate_recover_sec = 33.70s`, `verifier_exact_fb_sec = 41.07s`), `peak_rss = 1859.42 MiB <= 3072 MiB`.
  - Timeout margin: `verifier.timeout_sec = 600.0s` (`5.63x` oracle verify time, exceeding the `>= 4x` requirement).
- **Harbor `nop`**: `reward = 0.0`, **12/45 pass (33 fail)**, **0 exceptions**, `verify_sec = 32.43s`.

### Oracle vs Strong-Competent Baselines vs `CONTRACT.md` Ceilings
| Metric | Pooled Ceiling | Harbor Oracle Pooled | Pooled Headroom | Regime Ceiling | Harbor Oracle Max-Regime | Max-Regime Headroom | `wave_only` Pooled | `greedy` Pooled | `single_track` Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Wave** | `0.2050` | `0.12394` | **39.54%** | `0.2600` | `0.16320` | **37.23%** | `0.12230` | `0.15214` | `0.15771` |
| **Gap** | `0.0336` | `0.02432` | **27.61%** | `0.0452` | `0.03170` | **29.87%** | `0.02282` | `0.02484` | `0.07197` (**FAIL**) |
| **Change** | `0.0185` | `0.01401` | **24.25%** | `0.0240` | `0.01570` | **34.60%** | `0.02055` (**FAIL**) | `0.02190` (**FAIL**) | `0.04054` (**FAIL**) |
| **Routing** | `0.0485` | `0.03406` | **29.77%** | `0.0662` | `0.04075` | **38.45%** | `0.03818` | `0.06663` (**FAIL**) | `0.10114` (**FAIL**) |
| **Latent** | `0.0353` | `0.02416` | **31.57%** | `0.0446` | `0.03529` | **20.87%** | `0.03373` (reg **FAIL**) | `0.03633` (**FAIL**) | `0.07208` (**FAIL**) |
| **Readout** | `0.0309` | `0.02357` | **23.73%** | `0.0384` | `0.03184` | **17.07%** | `0.03307` (**FAIL**) | `0.03385` (**FAIL**) | `0.07008` (**FAIL**) |

- **Minimum headroom across all 12 continuous SLAs**: `17.07%` (`readout` max-regime), with binding pooled SLAs at `23.73%` (`readout`) and `24.25%` (`change`), and binding max-regime SLAs at `17.07%` (`readout`) and `20.87%` (`latent`) — squarely in the `15%–24%` sweet spot with `>= 15%` fair headroom everywhere.

## 5. Verdict
**`ready_for_c`** — All Role B blind verification, authenticity, anonymity, discrimination control, resource budget, and native Harbor 0.28.0 double-baseline gates passed cleanly.
