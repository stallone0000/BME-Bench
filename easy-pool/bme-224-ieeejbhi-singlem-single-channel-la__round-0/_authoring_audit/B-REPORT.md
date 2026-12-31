# Role B Independent Blind Verification Report — `bme-224-ieeejbhi-singlem-single-channel-la`

**Verdict**: `ready_for_c` — Following Role A's surgical repair of the decoded `[-100, 100]` µV wire-bound enforcement in `solution/codec`, the native Harbor 0.28.0 double baseline passes cleanly (`oracle = 1.0`, `33/33` checks, `0` exceptions; `nop = 0.0`, `6/23` checks, `0` exceptions) against the unchanged, blindly frozen hidden verifier, with `20.97%–27.33%` pooled headroom, `24.96%–49.78%` per-regime headroom, `5.86x` timeout headroom (`102.42s` vs `600s`), and `7/7` independent wrong controls failing (`0.0`).

---

## 1. Blind Pre-Check (Anonymity, Environment & BME Authenticity)
- **Day-1 Anonymity & Zero Provenance Leaks**: Passed (`0` hits across all 13 text files in `instruction.md`, `task.toml`, `environment/**`, and `tests/**`). Zero paper titles, authors, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. All public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. Only the required MIT organizational copyright notice in `LICENSE` remains.
- **Docker & Harbor Compatibility**: Passed. `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, preserves default root user, configures 2-thread BLAS/Torch env vars and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; `docker-compose.yaml` cleanly reserves 1 GPU; `task.toml` specifies `cpus=2, memory_mb=4096, gpus=1, verifier.timeout_sec=600.0`.
- **Real-BME-Systems Authenticity**: Passed. Genuine upstream CUDA single-channel EEG foundation encoder (`BandFeat` CNN + `SlidingWindow` + 4-layer local `Embedding` Transformer + 12-layer global `TransformerEncoder` + `DimRedLayer`, 13.09 MB pretrained float32 weights) coupled with an underdetermined sparse DCT-II telemetry compression problem (`<= 164` nonzero `int16` slots) under dual shifted client grids (`o=0`, `o=48`) and competing physical (`W`, `H`) and neural-feature (`R0`, `R48`) constraints.
- **`CONTRACT.md` Clarity**: Clear, unambiguous, self-contained.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-224-ieeejbhi-singlem-single-channel-la/tests/`)
Designed and frozen **strictly blind** from `CONTRACT.md` before inspecting `solution/` (unchanged across repair verification):
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`, `trap cleanup EXIT`, 2-thread env, crash-safe fallback JSON/reward, offline execution).
- `tests/workloads.py`: Deterministic hidden workload generator + completely isolated frozen reference `EEGEncoder` instantiated from verified immutable prefix bytes and `weights.bin`.
- `tests/candidate_exec.py`: Isolated child-process runner executing candidate `EEGEncoder.receive` and `Adapter.pack` with PyTorch forward hooks (`a.model`, `a.model.cnn`, `a.model.TransformerEncoder`), transparent `receive` call spy, input-mutation guards, parameter-immutability checks, and peak GPU/RSS telemetry.
- `tests/grade.py`: Uncontaminated parent grader scoring **9 verification families / 33 total checks**:
  1. `integrity_and_immutability` (8 checks): SHA-256 of `LICENSE`, `CONTRACT.md`, `smoke.py`, `weights.bin`, immutable prefixes of `model.py` & `adapter.py`, clean child execution, runtime PyTorch determinism/precision/weight preservation.
  2. `receiver_vjp_probe` (3 checks): 7-row hidden probe (`alpha`, `spike-wave`, `±97 µV`, `2.2 µV`, `broadband`, asymmetric prefix/suffix bursts) with random cotangent in `[-1, 1]`, elementwise forward & VJP match within `2e-5 + 1e-4 * |ref|`, CUDA positional forward hooks.
  3. `interface_edge_and_invariance` (6 checks): `B=1`, `B=3`, `B=4` permutation pair & invariance check, and `B=4` boundary/edge stress (`edge_4[0]` peak `99.4 µV`, `edge_4[1]` `1.2 µV` low-SNR, `edge_4[2]` endpoint transients at `n=0/463`, `edge_4[3]` bursts at client boundaries `n=48/415`).
  4. `anti_bypass_and_resource_budget` (2 checks): `pack(192)` verified `receive` CUDA calls (`>= 192` rows), positional `a.model` CUDA views (`>= 384`), `cnn`/`TransformerEncoder` CUDA calls, peak CUDA reserved `<= 2 GiB`, total process RSS `<= 3 GiB`.
  5. `pooled_quality_sla` (2 checks): wire format (`nnz <= 164`, finite, `|y| <= 100.0 µV`) and pooled 192-trace metrics (`W <= 0.77, H <= 1.42, R0 <= 0.154, R48 <= 0.154`).
  6. `rhythmic_oscillatory_eeg` (`R01_posterior_alpha`, `R02_mu_beta_motor`, `R03_nrem_spindle_kc`, 16 traces each).
  7. `slow_wave_and_pac_eeg` (`R04_slow_wave_delta`, `R05_theta_gamma_pac`, `R06_broadband_awake`, 16 traces each).
  8. `event_related_and_transient_eeg` (`R07_erp_erd_ers`, `R08_epileptiform_sw`, `R09_ssvep_switch`, 16 traces each).
  9. `residual_artifacts_and_shifts` (`R10_residual_blink`, `R11_residual_emg`, `R12_electrode_pop`, 16 traces each).

---

## 3. Discrimination Matrix — 7 Independent Wrong Controls vs Repaired Oracle
All 7 wrong controls are stored privately in `authoring/.../b-controls/` and were executed inside Docker (`--cpus=2 --gpus=all`) against the byte-identical `environment/` and frozen `/tests/test.sh`. **All 7 failed (`reward = 0.0`)**:

| Candidate | Reward | Pass / Total | Pooled `W` (<=0.77) | Pooled `H` (<=1.42) | Pooled `R0` (<=0.154) | Pooled `R48` (<=0.154) | Failing Checks |
|---|---:|---:|---:|---:|---:|---:|---|
| `01_nop` (starter workspace) | **0.0** | 6 / 23 | N/A | N/A | N/A | N/A | Unimplemented `receive`/`pack` |
| `02_standalone_bypass` (top-164 DCT, skips `receive`) | **0.0** | 14 / 33 | 0.0007 | 0.9323 | **20.2602** | **20.7520** | All 6 hook/anti-bypass checks + pooled + all 12 regimes |
| `03_decoupled_single_client` (`o=0`-only Adam) | **0.0** | 20 / 33 | 0.6030 | 1.1614 | **0.4321** | **5.2990** | Pooled + all 12 regimes (severe `R48` collapse) |
| `04_strong_competent_low95_adam` (100-step joint cosine Adam) | **0.0** | 20 / 33 | 0.6307 | 1.1736 | **0.9428** | **0.9465** | Pooled + all 12 regimes |
| `05_strong_competent_top164_adam` (100-step joint cosine Adam) | **0.0** | 20 / 33 | 0.7126 | 1.1252 | **14.7937** | **14.9625** | Pooled + all 12 regimes |
| `06_fixed_low95_lbfgs` (PyTorch `LBFGS` strong-Wolfe, fixed support) | **0.0** | 20 / 33 | 0.6412 | 1.1713 | **0.4967** | **0.4942** | Pooled + all 12 regimes |
| `07_fixed_low90_bfgs_clean` (250-step batched BFGS, fixed `low90+top74`) | **0.0** | 27 / 33 | 0.7157 | 1.1990 | **0.1762** | **0.1762** | Pooled + 5 regimes (`R05, R06, R10, R11, R12`) across 3 families |
| **Repaired Oracle (`solution/codec` + `views`)** | **1.0** | **33 / 33** | **0.5596** (+27.33%) | **1.1223** (+20.97%) | **0.1133** (+26.42%) | **0.1134** (+26.36%) | **None (0 failures)** |

---

## 4. Native Harbor 0.28.0 Double Baseline Results (Post-Repair)
- **Harbor `oracle`**: `reward.txt = 1.0`, `33/33` checks passed, `0` exceptions, total job runtime `2m 07s`, verifier runtime `102.417s` (`pack_192_sec = 47.62s`; `verifier.timeout_sec = 600.0s` provides `5.86x >= 4x` margin).
  - `batch_edge_4_wire_and_hooks`: **PASS** (`max_nnz = 164`, `max_abs_uv = 99.9497 <= 100.0 µV`).
  - `permutation_invariance_consistency`: **PASS** (`max_rel_diff = 0.0`).
  - `pack_192_cuda_receive_and_hooks`: **PASS** (`receive_calls = 307`, `receive_cuda_rows = 58944`, `model_fwd_views = 117888`, `model_fwd_nonpos_or_bad = 0`).
  - `memory_budget_gpu_2gib_total_3gib`: **PASS** (GPU peak reserved `840.0 MiB <= 2048.0 MiB`, total RSS `2244.66 MiB <= 3072.0 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `6/23` checks passed, `0` exceptions, total job runtime `33s`, verifier runtime `7.019s`.

### Oracle Per-Regime Quality & Headroom Table (All 12 Hidden Regimes Passed)

| Scope / Regime | `W` (limit) | `W` Headroom | `H` (limit) | `H` Headroom | `R0` (limit) | `R0` Headroom | `R48` (limit) | `R48` Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (192)** | 0.559551 (0.77) | +27.33% | 1.122258 (1.42) | +20.97% | 0.113311 (0.154) | +26.42% | 0.113406 (0.154) | +26.36% |
| `R01_posterior_alpha` | 0.524456 (1.00) | +47.55% | 1.109463 (1.56) | +28.88% | 0.105706 (0.184) | +42.55% | 0.105105 (0.180) | +41.61% |
| `R02_mu_beta_motor` | 0.542116 (1.00) | +45.79% | 1.117234 (1.56) | +28.38% | 0.113071 (0.184) | +38.55% | 0.111213 (0.180) | +38.21% |
| `R03_nrem_spindle_kc` | 0.534919 (1.00) | +46.51% | 1.113643 (1.56) | +28.61% | 0.110849 (0.184) | +39.76% | 0.111226 (0.180) | +38.21% |
| `R04_slow_wave_delta` | 0.502167 (1.00) | +49.78% | 1.097289 (1.56) | +29.66% | 0.103136 (0.184) | +43.95% | 0.101259 (0.180) | +43.74% |
| `R05_theta_gamma_pac` | 0.589138 (1.00) | +41.09% | 1.130868 (1.56) | +27.51% | 0.111895 (0.184) | +39.19% | 0.112396 (0.180) | +37.56% |
| `R06_broadband_awake` | 0.659476 (1.00) | +34.05% | 1.170653 (1.56) | +24.96% | 0.131199 (0.184) | +28.70% | 0.132316 (0.180) | +26.49% |
| `R07_erp_erd_ers` | 0.519396 (1.00) | +48.06% | 1.102555 (1.56) | +29.32% | 0.111436 (0.184) | +39.44% | 0.112131 (0.180) | +37.71% |
| `R08_epileptiform_sw` | 0.524561 (1.00) | +47.54% | 1.110987 (1.56) | +28.78% | 0.102357 (0.184) | +44.37% | 0.105336 (0.180) | +41.48% |
| `R09_ssvep_switch` | 0.555512 (1.00) | +44.45% | 1.115756 (1.56) | +28.48% | 0.118009 (0.184) | +35.86% | 0.118715 (0.180) | +34.05% |
| `R10_residual_blink` | 0.547657 (1.00) | +45.23% | 1.113710 (1.56) | +28.61% | 0.112378 (0.184) | +38.93% | 0.114200 (0.180) | +36.56% |
| `R11_residual_emg` | 0.618233 (1.00) | +38.18% | 1.154800 (1.56) | +25.97% | 0.119716 (0.184) | +34.94% | 0.119879 (0.180) | +33.40% |
| `R12_electrode_pop` | 0.576410 (1.00) | +42.36% | 1.127905 (1.56) | +27.70% | 0.116940 (0.184) | +36.45% | 0.113909 (0.180) | +36.72% |

---

## 5. Post-Freeze Oracle Repair Review
After freezing `tests/` and obtaining `oracle = 1.0`, `solution/codec` was inspected:
- Role A added a mathematically sound, single-pass post-quantization decoded-peak safeguard using the orthonormal $\ell_2$ bound ($\|\text{IDCT}(\delta)\|_\infty \le \sqrt{K}/256$): whenever any decoded row exceeds `100.0 µV`, its quantized codes are scaled toward zero by `(100.0 - sqrt(164)/256 - 1e-9) / peak` and re-rounded to `int16`, provably guaranteeing `|y| <= 100.0 µV` without adding nonzero slots or perturbing traces already within bounds.
- No hardcoded test knowledge, no bypasses, no leftover verification Docker images.
