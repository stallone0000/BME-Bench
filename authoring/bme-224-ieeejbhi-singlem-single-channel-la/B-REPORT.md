# Role B Independent Blind Verification Report — `bme-224-ieeejbhi-singlem-single-channel-la`

**Verdict**: `needs_a_repair` (1 surgical oracle defect caught by blind boundary check: `solution/codec` omits decoded `[-100, 100]` µV wire-bound enforcement on a valid `99.4` µV input; all 12 hidden clinical EEG regimes, pooled quality SLA, VJP probe, anti-bypass hooks, and memory/runtime budgets pass cleanly with 21%–48% headroom).

---

## 1. Blind Pre-Check (Anonymity, Environment & BME Authenticity)
- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Scanned `instruction.md`, `task.toml`, and all files in `environment/**` (including `weights.bin`). Zero paper titles, authors, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. Only the standard MIT organizational copyright notice in `LICENSE` remains.
- **Docker & Harbor Compatibility**: Passed. `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, preserves default root user, sets 2-thread BLAS/Torch env vars and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; `docker-compose.yaml` cleanly reserves 1 GPU; `task.toml` specifies `cpus=2, memory_mb=4096, gpus=1, verifier.timeout_sec=600.0`.
- **Real-BME-Systems Authenticity**: Passed. Genuine upstream CUDA single-channel EEG foundation encoder (`BandFeat` CNN + `SlidingWindow` + 4-layer local `Embedding` Transformer + 12-layer global `TransformerEncoder` + `DimRedLayer`, 13.09 MB pretrained weights) coupled with an underdetermined sparse DCT-II telemetry compression problem (`<= 164` nonzero `int16` slots) under dual shifted client grids (`o=0`, `o=48`) and competing physical (`W`, `H`) and neural-feature (`R0`, `R48`) constraints.
- **`CONTRACT.md` Clarity**: Clear, unambiguous, self-contained.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-224-ieeejbhi-singlem-single-channel-la/tests/`)
Designed and frozen **strictly blind** from `CONTRACT.md` before inspecting `solution/`:
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`trap cleanup EXIT`, 2-thread env, crash-safe fallback JSON/reward).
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

## 3. Discrimination Matrix — 7 Independent Wrong Controls vs Oracle
All 7 wrong controls were kept privately in `authoring/.../b-controls/` and executed inside Docker (`--cpus=2 --gpus=all`) against the frozen `/tests/test.sh`. **All 7 failed (`reward = 0.0`)**:

| Candidate | Reward | Pass / Total | Pooled `W` (<=0.77) | Pooled `H` (<=1.42) | Pooled `R0` (<=0.154) | Pooled `R48` (<=0.154) | Failing Checks |
|---|---:|---:|---:|---:|---:|---:|---|
| `01_nop` (starter workspace) | **0.0** | 6 / 23 | N/A | N/A | N/A | N/A | Unimplemented `receive`/`pack` |
| `02_standalone_bypass` (top-164 DCT, skips `receive`) | **0.0** | 14 / 33 | 0.0007 | 0.9323 | **20.2602** | **20.7520** | All 6 hook/anti-bypass checks + pooled + all 12 regimes |
| `03_decoupled_single_client` (`o=0`-only Adam) | **0.0** | 20 / 33 | 0.6030 | 1.1614 | **0.4321** | **5.2990** | Pooled + all 12 regimes (severe `R48` collapse) |
| `04_strong_competent_low95_adam` (100-step joint cosine Adam) | **0.0** | 20 / 33 | 0.6307 | 1.1736 | **0.9428** | **0.9465** | Pooled + all 12 regimes |
| `05_strong_competent_top164_adam` (100-step joint cosine Adam) | **0.0** | 20 / 33 | 0.7126 | 1.1252 | **14.7937** | **14.9625** | Pooled + all 12 regimes |
| `06_fixed_low95_lbfgs` (PyTorch `LBFGS` strong-Wolfe, fixed support) | **0.0** | 20 / 33 | 0.6412 | 1.1713 | **0.4967** | **0.4942** | Pooled + all 12 regimes |
| `07_fixed_low90_bfgs_clean` (250-step batched BFGS, fixed `low90+top74`) | **0.0** | 27 / 33 | 0.7157 | 1.1990 | **0.1762** | **0.1762** | Pooled + 5 regimes (`R05, R06, R10, R11, R12`) |
| **Oracle (`solution/codec` + `views`)** | **0.0*** | **32 / 33** | **0.5596** (+27.3%) | **1.1223** (+21.0%) | **0.1133** (+26.4%) | **0.1134** (+26.4%) | **ONLY `batch_edge_4_wire_and_hooks` (`max|y|=100.4985 > 100.0 µV`)** |

---

## 4. Native Harbor 0.28.0 Double Baseline Results
- **Harbor `nop`**: `reward.txt = 0.0`, 0 exceptions, `6/23` checks passed, verifier runtime `2.99s` (total job `20s`).
- **Harbor `oracle`**: `reward.txt = 0.0` (32/33 passed, 1 failed), 0 exceptions, verifier runtime `95.45s` (`pack_192_sec = 21.82s`; `verifier.timeout_sec = 600s` gives `6.3x` margin), GPU peak reserved `840.0 MiB <= 2048 MiB`, total process RSS `2257.76 MiB <= 3072 MiB`.

### Oracle Per-Regime Quality & Headroom Table (All 12 Hidden Regimes Passed)

| Scope / Regime | `W` (limit) | `W` Headroom | `H` (limit) | `H` Headroom | `R0` (limit) | `R0` Headroom | `R48` (limit) | `R48` Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (192)** | 0.5596 (0.77) | +27.33% | 1.1223 (1.42) | +20.97% | 0.1133 (0.154) | +26.42% | 0.1134 (0.154) | +26.36% |
| `R01_posterior_alpha` | 0.5245 (1.00) | +47.55% | 1.1095 (1.56) | +28.88% | 0.1057 (0.184) | +42.55% | 0.1051 (0.180) | +41.61% |
| `R02_mu_beta_motor` | 0.5421 (1.00) | +45.79% | 1.1172 (1.56) | +28.38% | 0.1131 (0.184) | +38.55% | 0.1112 (0.180) | +38.21% |
| `R03_nrem_spindle_kc` | 0.5349 (1.00) | +46.51% | 1.1136 (1.56) | +28.61% | 0.1108 (0.184) | +39.76% | 0.1112 (0.180) | +38.21% |
| `R04_slow_wave_delta` | 0.5022 (1.00) | +49.78% | 1.0973 (1.56) | +29.66% | 0.1031 (0.184) | +43.95% | 0.1013 (0.180) | +43.74% |
| `R05_theta_gamma_pac` | 0.5891 (1.00) | +41.09% | 1.1309 (1.56) | +27.51% | 0.1119 (0.184) | +39.19% | 0.1124 (0.180) | +37.56% |
| `R06_broadband_awake` | 0.6595 (1.00) | +34.05% | 1.1707 (1.56) | +24.96% | 0.1312 (0.184) | +28.70% | 0.1323 (0.180) | +26.49% |
| `R07_erp_erd_ers` | 0.5194 (1.00) | +48.06% | 1.1026 (1.56) | +29.32% | 0.1114 (0.184) | +39.44% | 0.1121 (0.180) | +37.71% |
| `R08_epileptiform_sw` | 0.5246 (1.00) | +47.54% | 1.1110 (1.56) | +28.78% | 0.1024 (0.184) | +44.37% | 0.1053 (0.180) | +41.48% |
| `R09_ssvep_switch` | 0.5555 (1.00) | +44.45% | 1.1158 (1.56) | +28.48% | 0.1180 (0.184) | +35.86% | 0.1187 (0.180) | +34.05% |
| `R10_residual_blink` | 0.5477 (1.00) | +45.23% | 1.1137 (1.56) | +28.61% | 0.1124 (0.184) | +38.93% | 0.1142 (0.180) | +36.56% |
| `R11_residual_emg` | 0.6182 (1.00) | +38.18% | 1.1548 (1.56) | +25.97% | 0.1197 (0.184) | +34.94% | 0.1199 (0.180) | +33.40% |
| `R12_electrode_pop` | 0.5764 (1.00) | +42.36% | 1.1279 (1.56) | +27.70% | 0.1169 (0.184) | +36.45% | 0.1139 (0.180) | +36.72% |

---

## 5. Defect Requiring Role A Repair (`needs_a_repair`)

### Defect: `ORACLE_VIOLATES_DECODED_100UV_BOUND`
- **Contract Clause (`environment/CONTRACT.md`)**:
  - Input domain: *"Each row is one uninterrupted offline scalp EEG segment after nominal 0.5–50 Hz conditioning, with finite samples of magnitude at most 100 and positive distortion denominator as defined below."*
  - Hard wire invariant: *"For a code row q, the reconstructed microvolt trace y is `scipy.fft.idct(q.astype(float64)/128, type=2, norm='ortho')` along time, using all 464 entries... Every decoded sample must be within [−100,100] µV inclusive."*
  - Binary reward: *"Reward is binary, with zero for any missing, malformed, nonfinite or out-of-bounds result or failed requirement."*
- **Reproducible Counterexample**:
  - Trace `edge_4[0]` from `tests/workloads.py` (`make_small_and_edge_probes(seed=20260713)`): 4th-order zero-phase Butterworth `[0.5, 50.0]` Hz conditioned scalp EEG segment with `max|x| = 99.4000 µV <= 100.0`, `rms = 24.951 µV`, `max|DCT(x)| = 227.84`, `D = 4515.268 > 0`, `97.93%` energy inside `0.5–50 Hz`.
  - `solution/codec` line 95 returns `torch.zeros_like(coeff).scatter_(1,where,out).mul_(128).round_().clamp_(-32768,32767).short()` without checking or enforcing `|y| <= 100.0`.
  - Exact float64 `scipy.fft.idct(q/128, type=2, norm="ortho")` of `solution/codec`'s packet on `edge_4[0]` produces **`max|y| = 100.498492 µV > 100.0 µV`**, failing `batch_edge_4_wire_and_hooks`.
- **Surgical One-Pass Fix for Role A (`solution/codec`)**:
  - Add a decoded-amplitude safeguard after BFGS / quantization (and optionally a tiny soft barrier `torch.relu(y.abs() - 99.8).square().sum(1)` inside `evaluate(z)`): for any row whose decoded `scipy.fft.idct(q.astype(float64)/128, type=2, norm="ortho")` has `peak > 100.0`, scale `out[i]` (or `q[i]`) slightly downward (e.g., iterative `scale *= 99.95 / peak`, re-rounding to `int16`) until `max|idct(q[i]/128)| <= 100.0` (while preserving `nnz <= 164`). This affects zero traces whose peak is already `<= 100.0` (leaving all 192 quality metrics untouched!) and guarantees 100% contract compliance on legal high-amplitude EEG segments up to `±100 µV`.
