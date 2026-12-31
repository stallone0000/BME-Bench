# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-294-miccai-sutureformer-learning-surgi`

**Verdict:** `ready_for_luna`  
**Score:** `96 / 100`  
**Defects:** `0`

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `pub_year = 2026`, MICCAI 2026 (`arXiv:2603.26720`) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists on disk: **28,157 bytes** | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` (symlink to prefetched PDF): valid **11-page PDF 1.7** (2.4 MB; `pdfinfo` confirms exact title & authors) | PASS |
| `PROVENANCE.md` mapping | Explicitly maps Paper §§2, 2.1–2.4, Eqs. 1–5, §§3–4, Table 1 to exact upstream files in `sutureformer/{datasets,models,utils,trainers,metrics}/` | PASS |
| `upstream-repo/` pinned `head_sha` | `git -C upstream-repo rev-parse HEAD` == `21dece4dbcb2fe8ab90f097b21e75f38185bd25e` (exact match to `seed_spec.json`) | PASS |
| Substantive critical-path code integration | `environment/collate.py`, `environment/direction_map.py`, and `environment/guidance.py` match upstream `sutureformer/` files byte-for-byte; `evaluator.py`, `guidance_extrapolation.py`, and `model.py` directly adapt `Evaluator._rollout_batch`, `generate_test_guidance`, and `SutureFormer` (`Navigator(nn.Module)`). Verified `standalone_bypass = 0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- Ran case-insensitive grep across all files in `tasks/bme-294-miccai-sutureformer-learning-surgi/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title (`sutureformer`), author names, venue (`miccai`), arXiv ID (`2603.26720`), DOI, GitHub/GitLab URLs, `http://`/`https://`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches (`ZERO_LEAKS`)**.
- No task-root `README.md` exists.
- `task.toml` specifies `author_name = "BME-Bench"` and contains no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Resource Hygiene (PASS)

- **Authentic Surgical Robotics & Endoscopic Vision Problem**: Grounded in surgical needle trajectory forecasting in pixel space. Requires tightly coupled multi-modal inference: sub-pixel endoscopic tissue drift registration from moving RGB crops, curved metallic half-circle shank extraction under weak-perspective foreshortening (`rho in [0.45, 1.0]`), decoupling linear tissue drift from single-cycle sinusoidal needle-center oscillation (`<= 4 px`), load-adaptive angular calibration against 24 noisy frontoparallel jig demonstrations (`±7%` gain + smooth progress deviation `<= 0.05 rad`), and calibrated 9-action softmax compass navigation balancing path/kinematic errors against Direction Brier uncertainty under hard motion limits. Not a JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and executes 100% offline deterministically on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Memory & Timeout Headroom**: Peak combined child+verifier memory is `727.77 MiB` (`4.2×` below the `3072 MiB` / 3 GiB limit). Verifier wall time is `47.125 s` (`12.7×` below the `600.0 s` verifier timeout).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination (PASS)

- **No Algorithm Leakage / No Self-Fuzzable Shortcut**: `CONTRACT.md` specifies physical geometry, sensor characteristics, coordinate/rounding conventions, API signatures, operating limits, metric formulas, and SLA ceilings without prescribing any closed-form solver algorithm.
- **Solution Integrity**: `solution/solve.sh` strictly copies `solution/{model,guidance_extrapolation}.py` into `/workspace/`. Zero references to `/tests/` or verifier internals.
- **SHA-256 Harness Integrity**: All 7 immutable harness digests and both starter modifiable digests in `tests/verify.py` match the actual files in `environment/` byte-for-byte.
- **Wrong-Control Discrimination (Verified via `b-controls/*/logs/results.json`)**:
  - `nop`: `reward = 0.0` (`16/97`, `12/12` regimes failed, pooled ADE `19.3321 px`).
  - `standalone_bypass`: `reward = 0.0` (`18/97`, caught by both `anti_bypass.guidance_uses_demos` and `anti_bypass.policy_uses_guidance` + `12/12` regimes failed).
  - `decoupled_naive`: `reward = 0.0` (`19/97`, hard motion-limit violations + `12/12` regimes failed).
  - `strong_competent_baseline` (RGB phase-correlation drift + tilted-ellipse NLLS with load gain + 2-neighbor compass head): `reward = 0.0` (`22/97`, passes all 22 system/behavioral/anti-bypass/invariant checks, fails all 5 pooled and `12/12` regimes, pooled ADE `5.0872 px`).
  - `a_strong_check` (Role A's ultra-strong baseline with tissue registration, trimmed ellipse, soft-L1 shaft/pin/harmonic fit, and identical compass head): `reward = 0.0` (`45/97`, passes all 22 system/invariant checks and acceleration, fails 4/5 pooled and `12/12` regimes, pooled ADE `2.2016 px`).
- **Fair Oracle Headroom**: Every pooled metric has `22.85%–33.76%` headroom; every worst-regime metric has `15.70%–33.26%` headroom (minimum is worst-regime FDE `1.2983 <= 1.540` = `15.70%` in `heavy_load_mismatch`). Zero host-load microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Inspected Role B's native Harbor 0.28.0 receipts directly (recorded after the final `tests/phantom_sim.py` timestamp):

| Run | Receipt Path | `reward.txt` | `exception_info` | Hidden Suite | Runtime / Peak RAM |
|---|---|---:|---|---|---|
| **Oracle** | `synth/b-verify-jobs/bme-294-miccai-sutureformer-learning-surgi-oracle/bme-294-miccai-sutureformer-lear__jY9ngYx` | `1.0` | `null` (job & trial) | `1,152` movies (`12/12` regimes passed, `0` hard violations, max replay diff `0.000122 px`, pooled ADE `0.7668`, FD `1.1293`, Vel `0.1653`, Acc `0.1232`, Brier `0.1696`) | `47.125 s` / `727.77 MiB` |
| **Nop** | `synth/b-verify-jobs/bme-294-miccai-sutureformer-learning-surgi-nop/bme-294-miccai-sutureformer-lear__3XU4WkA` | `0.0` | `null` (job & trial) | `1,152` movies (`0/12` regimes passed, pooled ADE `19.3321`, FD `30.4891`, Vel `3.1154`, Acc `0.4505`, Brier `0.8889`) | `37.068 s` / `728.01 MiB` |

---

## 6. Direct Ground-Truth Spot-Checks Against `CONTRACT.md` (PASS)

1. **Direction Brier Score (`tests/metrics.py` L169–184 vs `CONTRACT.md` L42–43)**: Confirmed exact match — `w[0] = q[0] - q0` uses true previous tip `q0 = truth[n_obs - 1]`; `w[k]` is cast to `float32` and divided componentwise by `(1263.0, 901.0)`; norm `< 1e-6` maps to idle (`8`), otherwise `argmax` cosine similarity over `DIRECTION_VECTORS_F32[:8]` (smallest index wins ties); sum of squared differences to one-hot expert averaged over `H`.
2. **Float32 Trace Replay & Operating Limits (`tests/metrics.py` L107–155 vs `CONTRACT.md` L31–32, 38)**: Confirmed exact match — initial `pos` matches `stream.py` (`float64` division by `[1263, 901]` then `float32` cast), `float32` softmax weighted direction times magnitude, clamp `[0, 1]`, scale `(1263.0, 901.0)`, `<= 0.001 px/component` tolerance, guidance in `[0, 1]`, magnitude in `[0, 0.05]`, step `<= 13.0 px`, acceleration `<= 8.0 px/frame²`.
3. **Keyframe Indexing, Discrete Fréchet & Natural Cubic Spline (`tests/metrics.py` L53–68, 157–164 & `tests/phantom_sim.py` L371–379 vs `CONTRACT.md` L16–20, 39–40)**: Confirmed exact match — `L = 8s + 1`, `n_obs = (cut_kf - 1)s + 1`, observed pins rounded with IEEE tie-to-even (`np.rint`), natural cubic spline (`bc_type="natural"`) through observed pins only, future keyframes indexed at `k = s-1, 2s-1, ..., H-1` (`k+1` divisible by `s`, excluding cut), exact DP discrete Fréchet distance.
