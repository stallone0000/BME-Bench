# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-181-ieeetbme-eegdm-learning-eeg-repres`

- **Task ID**: `bme-181-ieeetbme-eegdm-learning-eeg-repres` (Round 2)
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`linux/arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Status | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | [seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/seed_spec.json): `pub_year = 2026`, IEEE TBME, DOI `10.1109/tbme.2026.3740193` |
| `paper.txt` exists (`>= 14,000` chars) | **PASS** | `67,535` bytes on disk (`authoring/.../paper.txt`) |
| `paper.pdf` exists & valid PDF | **PASS** | Valid PDF 1.7, 14 pages, Title: *"EEGDM: Learning EEG Representation with Latent Diffusion Model"* |
| `PROVENANCE.md` maps Paper <-> Repo | **PASS** | [PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/PROVENANCE.md) maps Sections III-A–IV-D, Eqs. 1–6, Figs. 1 & 4, and Tables I–IX to exact upstream file/line ranges (`model.py:17–88`, `diffusion/gaussian_diffusion.py:153–230,232–344,682–788`, `train.py`, `Augmentation.py`, `EEG_Encoder_ViT.py`, `generation/generate_synthetic_data.py`) |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD == 905f73db82d447555aba4e50eabba7496c169df9` |
| Substantive upstream code on critical path | **PASS** | Executed [check_grounding.py](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/check_grounding.py): 7/7 exact AST matches (`PCAEmbedder.__init__`, `pca_encoder`, `inv_pca_decoder`; `GaussianDiffusion.__init__`, `q_sample`, `p_mean_variance`, `_predict_xstart_from_eps`). [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/worker.py) instantiates both upstream classes in separate persistent processes; [verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py) enforces exact SHA-256 digests on [engine.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/engine.py), [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/worker.py), and pre-marker upstream prefixes of [model.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/model.py) (1,932 B) and [gaussian_diffusion.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/gaussian_diffusion.py) (10,257 B), invokes `engine.reverse` -> `GaussianDiffusion.p_mean_variance(..., clip_denoised=False)` -> `_predict_xstart_from_eps` on every scored and unscored record, and proves `standalone-bypass == 0.0` via `code_bottleneck_actually_used` |

*Minor non-blocking observation*: Role B's independent hidden generator ([workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/workloads.py)) generates orthonormal temporal EEG bases analytically and draws `x` via the exact scalar formula equivalent to `GaussianDiffusion.q_sample` rather than directly invoking `PCAEmbedder.pca_encoder`/`q_sample` during workload synthesis; however, the actual critical evaluation path through `worker.py` and `engine.reverse` genuinely executes the AST-verified upstream `PCAEmbedder` and `GaussianDiffusion` classes.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

| Check | Status | Details |
|---|---|---|
| Paper title / authors / venue / DOI / arXiv / repo URL in agent-visible files | **PASS** | `grep` scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`: **0 hits** |
| Local usernames, hostnames, internal groups, `/data/shared`, domestic mirror URLs in `tasks/.../` | **PASS** | Full recursive scan of `tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/`: **0 hits**; zero URLs/domains/symlinks/hidden files |
| `task.toml` metadata & verifier env hygiene | **PASS** | [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/task.toml) has `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 900.0`, and **no** `[verifier.environment]` section |
| Public handoff digest integrity | **PASS** | All 9 public files match their exact SHA-256 digests in [PUBLIC-HANDOFF.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/PUBLIC-HANDOFF.md) |

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic BME Signal Processing**: The task models a multi-view 8-electrode 200 Hz scalp-EEG recorder with zero-sum average-referenced scalp topography, 20-component temporal patch basis, dual semi-Markov neural/contact renewal clocks, episode-coupled neural/motion-artifact AR(1) drift, correlated bivariate-normal thresholded polarity and irreversible backup-lead-bank monitors with 2% joint digital bit-error, age-dependent lead settling, asymmetric inter-view delays, colored AR(1) sensor noise, and complete packet-loss outages, coupled to an unclipped latent Gaussian diffusion reverse operator (`GaussianDiffusion.p_mean_variance`) across a strict two-process 512-float bottleneck. This is genuinely grounded biomedical signal inference, not an offline stdin/stdout JSONL puzzle or generic `model.fit()` wrapper.
- **Dockerfile & Offline Determinism**: [Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/Dockerfile) uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins `TORCH_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically.
- **Memory & Runtime Budget**: Peak combined `VmHWM` across `source + target + verifier` is `2078.8 MiB <= 3072 MiB` (3 GiB cap); verifier elapsed time is `178.0 s` (`5.06×` margin under `900 s`); max per-request latency is `1.447 s <= 45.0 s`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-Shortcut & No Recipe Leak**: [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/CONTRACT.md) fully and unambiguously defines the physical forward model, coordinates, hard checks, perturbation consistency identity, and scoring formulas without leaking closed-form algorithmic recipes (no specification of whitened sufficient-statistic packing, correlation-angle BVN quadrature/gradient/Hessian identities, or semi-Markov episode boundary factorization).
- **100% Fairness & Headroom**: Every hard check, tolerance, metric formula, and ceiling enforced by [verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py) is explicitly stated in [instruction.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/instruction.md) + [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment/CONTRACT.md). All 25 continuous SLA checks (20 per-regime + 5 pooled) have `>= 15.0%` oracle headroom (pooled: Voltage `+26.6%`, Detail `+20.0%`, Gap `+25.3%`, Spectrum `+25.0%`, Uncertainty `+15.5%`; binding regime margin: `regime_1_motion_drift` Uncertainty `+15.0%`). Zero flaky host-load microbenchmarks.
- **Wrong-Control & Previous-Round Winner Discrimination**:
  - Role B ([B-REPORT.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/B-REPORT.md) + `b-controls/results/*.json`) proved 5/5 controls score `0.0`:
    - `ctrl1_nop`: `0.0` (7/56 pass, 9/9 families failed)
    - `ctrl2_standalone_bypass`: `0.0` (39/56 pass, 8/9 families failed; fails `code_bottleneck_actually_used`, all 10 exact checks, pooled `Detail` & `Uncertainty`)
    - `ctrl3_decoupled_myopic_patch`: `0.0` (42/56 pass, 7/9 families failed)
    - `ctrl4_strong_no_monitor` (competent full-model baseline including `backup`/`settle`/1600-state semi-Markov FB, omitting only data-conditioned truncated BVN monitor coupling): `0.0` (46/56 pass, 6/9 families failed; exactness errors up to `1.32` on `m`, `20.0` on `S`, `5.69` on `L`, `0.414` on `H`)
    - `ctrl5_strong_viterbi_map_kalman` (competent monitor-aware Viterbi MAP + Kalman smoother): `0.0` (41/56 pass, 7/9 families failed; fails all 10 exact checks AND violates `Uncertainty` ceiling across all 4 regimes `3.78–4.37 > 3.59` and pooled `4.073 > 3.50`)
  - Round 1 winner (`r1_winner` from [HARBOR-SOL62M-R1.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/HARBOR-SOL62M-R1.json)): Role A directly verified `r1_winner` scores `1.0` on R1 and `0.0` on R2 (failing all 4 regimes across all 5 metrics); moreover `ctrl4_strong_no_monitor` strictly dominates R1's winning strategy and still fails 6/9 families (`0.0`) on Role B's independent hidden verifier.
- **Oracle Cleanliness**: [solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/solution/solve.sh), [encoder.inc](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/solution/encoder.inc), and [denoiser.inc](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/solution/denoiser.inc) are pure NumPy/SciPy numerical inference with zero `/tests/` references, zero file I/O, and zero subprocesses.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Timestamps confirm all task and test files were finalized by `16:09:29` prior to Harbor oracle (`16:24:37`) and nop (`16:25:24`) runs.

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-181-ieeetbme-eegdm-learning-eeg-repres-oracle/bme-181-ieeetbme-eegdm-learning__q2QiL6z`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `n_errors: 0`
  - `verifier/results.json`: **`56 / 56` pass, `0` fail** across all 9 families (`elapsed_sec = 178.0`, `max_request_sec = 1.447`, `peak_rss_mib.total = 2078.8`, max exactness error `2.50e-12 <= 2e-5`, max perturbation error `5.78e-9 <= 2e-4`)
- **Nop** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-181-ieeetbme-eegdm-learning-eeg-repres-nop/bme-181-ieeetbme-eegdm-learning__gF6Ms77`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `n_errors: 0`
  - `verifier/results.json`: **`7 / 56` pass, `49` fail**

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Perturbation Jacobian Identity** ([verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py#L407-L433)): Under `x[i] | s[i] ~ N(sqrt(q) F s[i], (1-q) I)` with `F^T F = I_D`, perturbing `x[i] -> x[i] ± 0.0001 F v` shifts the natural parameter of `s[i]` by `±0.0001 * sqrt(q)/(1-q) v`. Exponential-family differentiation gives `((1-q)/sqrt(q)) * (m+[j] - m-[j]) / 0.0002 -> Cov(s[j], s[i]) v`, which equals `L[i-1] v`, `S[i] v`, and `L[i]^T v` for `j = i-1, i, i+1`. Matches `CONTRACT.md` and verifies to `<= 5.78e-9` on the oracle.
2. **Spectral Log-Band Power** ([verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py#L253-L263)): Unnormalized 200-point `np.fft.rfft` at 200 Hz yields 1 Hz bin spacing; half-open bands `[1,4), [4,8), [8,13), [13,31)` map to exact slices `1:4, 4:8, 8:13, 13:31`, squared magnitudes divided by `20000.0`, transformed by `np.log1p`, and MSE averaged over patches, electrodes, and bands. Exact match to `CONTRACT.md`.
3. **Uncertainty & PSD Lower-Triangle Convention** ([verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py#L230-L238), [L265-L275](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py#L265-L275)): Uses `UPLO="L"` for both `eigvalsh` PSD checks (`>= -1e-7`) and `eigh` eigenbasis projection (`w = sqrt(lambda + 0.01)`, average of `w + (e^2 + 0.01)/w`). Exact match to `CONTRACT.md`.
4. **Front-End Monitor & Dual-Clock Renewal Semantics** ([workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/workloads.py#L67-L99), [exact_ref.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/exact_ref.py#L315-L345)): Old opposite label used on simultaneous expiry, `0.02` joint fair-bit replacement (`0.98 * P_raw + 0.005`), irreversible `d_new = max(d, w[1])`, contact `flip` applied iff contact clock expired, and no monitor conditioning after final patch `P-1`. Blind independent `exact_ref.py` agrees with the oracle to `2.50e-12` across all 10 exactness checks.

---

## Final Decision

All mandatory audit gates pass with zero defects. Approved as **`ready_for_luna`** (`score = 96`).
