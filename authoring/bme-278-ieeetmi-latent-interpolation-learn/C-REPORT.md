# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-278-ieeetmi-latent-interpolation-learn`

**Verdict:** `ready_for_luna`  
**Score:** `96 / 100`  
**Defects:** `0`

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Verification

- **Seed Paper Grounding:** PASS
  - `seed_spec.json` records `pub_year = 2026` (*Latent Interpolation Learning Using Diffusion Models for Cardiac Volume Reconstruction*, IEEE TMI 2026, DOI `10.1109/tmi.2026.3743631`; local preprint `arXiv:2508.13826v4`, 24 Jul 2026).
  - `authoring/bme-278-ieeetmi-latent-interpolation-learn/paper.pdf` exists and is a valid PDF 1.7 document (14 pages).
  - `authoring/bme-278-ieeetmi-latent-interpolation-learn/paper.txt` exists with `70,797` bytes/chars (`>= 14,000` chars).
- **Official Upstream Repo Grounding:** PASS
  - `authoring/bme-278-ieeetmi-latent-interpolation-learn/upstream-repo/` exists and `git rev-parse HEAD` resolves to `611a4e27889718fde6f6b6bb269c9fb295533855`, matching `seed_spec.json` and `PROVENANCE.md` exactly.
  - `PROVENANCE.md` maps concrete paper sections/equations (`II (1–3)`, `III-A (4–8)`, `III-B (9–11)`, `IV–V`) to exact upstream repo files (`src/diffusions/gaussian_diffusion.py`, `src/samplers/spaced_sampler.py`, `src/trainers/aekl_trainer.py`, `configs/aekl/2d_aekl4.yaml`, `src/models/models.py`, `src/models/calid/{controlnet,unet}.py`, `src/evaluators/diffusion_evaluator.py`, `src/interpolators/general.py`), all confirmed present on disk.
  - Direct source inspection confirms substantive upstream code integration on the critical execution path: `environment/sampler.py` adapts `SpacedSampler`, `space_timesteps`, `make_schedule`, `ddim_sample_iter`, `ddim_sample`, and `make_beta_schedule`; `environment/models.py` adapts `Volume` (`vae_encode`, `vae_decode`, `prepare_condition`, `upsample`); `environment/general.py` adapts `BaseInterpolator` and `LinearInterpolator`.
  - Role B verified `ctrl2_bypass` (AST tamper) and `ctrl2b_monkeypatch` (runtime patching of `Score`/`SpacedSampler`) both fail with `reward = 0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-Visible Surface (`instruction.md`, `task.toml`, `environment/**`):** PASS (0 leaks)
  - Full case-insensitive scan across `instruction.md`, `task.toml`, and all files under `environment/` (including `strings` extraction on binary `environment/filters.bin`) found **zero** occurrences of the paper title, author names, venue (`IEEE`/`TMI`), DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, `CaLID`, or `UK Biobank`.
  - `environment/LICENSE` contains only generic Apache 2.0 text and the standard OpenAI MIT notice for `sampler.py` without leaking paper/repo identity.
- **Entire Task Tree Hygiene (`tasks/bme-278-ieeetmi-latent-interpolation-learn/`):** PASS (0 leaks)
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Task Metadata (`task.toml`):** PASS
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource settings (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic Biomedical Engineering Computation:** PASS
  - Coupled two-stage cardiac cine MRI reconstruction problem:
    1. Segmented Cartesian 2-repeat cine k-space acquisition recovery under unknown static + single-cycle sinusoidal per-shot translational motion, complex Gaussian receiver noise, and sparse heavy complex interference.
    2. Hierarchical 4× sparse through-plane short-axis cine interpolation (5 anchors → 17 dense slices × 8 cardiac phases) over curved/bowed, tapering, twisting, contracting biventricular phantoms, coupled through a frozen 4-step deterministic DDIM latent diffusion engine (`SpacedSampler` + `Score` + `Codec`).
  - Not a synthetic JSONL stdin/stdout puzzle and not a generic `model.fit()` wrapper.
- **Container & Runtime Rules (`environment/Dockerfile`):** PASS
  - Uses authorized base image `FROM bmebench-base-imaging-gpu:arm64`.
  - Preserves default `root` user, pins 2-thread CPU determinism (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), runs 100% offline with zero network calls or external downloads.
  - Combined peak RSS verified at `1432.94 MiB` (`<= 3072 MiB` / `3 GiB` limit).
- **Solution Integrity (`solution/solve.sh`, `acquisition.py`, `conditioning.py`):** PASS
  - `solve.sh` only copies `acquisition.py` and `conditioning.py` into `/workspace` and wires the two permitted method bodies in `models.py` and `general.py`.
  - Zero access to `/tests/`, zero hardcoded ground truth or intensity hacks; implements genuine k-space graph synchronization + circular regression, Hermitian 4-way outlier-robust combination, overlap-add DCT Wiener denoising, temporal patch-SVD denoising, template-shifted symmetric Farneback/Sobel optical flow, curved Lagrangian through-plane acceleration, and 3-step linearized steering of the frozen `Score` model.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Anti-Shortcut & Non-Leakage:** PASS
  - `CONTRACT.md` specifies the physical forward model, interfaces, frozen engine semantics, and exact evaluation metrics without leaking closed-form solver recipes.
  - Neither self-fuzzable nor trivially self-certifiable.
- **100% Fairness & Headroom:** PASS
  - Every tested requirement, coordinate/DFT convention, hard invariant, metric formula, and passing cap is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
  - Oracle achieves `>= 15%` headroom on every metric, both pooled and worst-regime:
    - Pooled headroom: `anchor +20.21%`, `missing +19.46%`, `edge +18.87%`, `cine +19.84%`, `blood +20.33%`, `area +22.05%`.
    - Worst-regime headroom: `anchor +17.60%`, `missing +18.76%`, `edge +18.56%`, `cine +19.58%`, `blood +20.42%`, `area +28.48%`.
- **Competent Baseline & Round-0 Winner Discrimination:** PASS
  - Verified directly against `authoring/bme-278-ieeetmi-latent-interpolation-learn/b-controls/logs/*/results.json`:
    - `ctrl1_nop` (Harbor `nop`): `reward = 0.0` (`5/109`).
    - `ctrl2_bypass` (AST tamper): `reward = 0.0` (`4/109`).
    - `ctrl2b_monkeypatch` (runtime patch of `Score`/`SpacedSampler`): `reward = 0.0` (`7/109`).
    - `ctrl3_naive` (repeat-avg IFFT + raw prior): `reward = 0.0` (`7/109`).
    - `ctrl4_strong` (static shot + outlier screen + 3D Wiener + Demons + raw prior): `reward = 0.0` (`7/109`).
    - `ctrl5_round0_winner` (Round 0 winning strategy — oracle acquisition + pairwise Farneback + 5-step fixed-point inversion): `reward = 0.0` (`81/109`; fails 9 regimes + pooled `missing`, `edge`, `cine`, `blood`, `area`).
    - `ctrl6_pairwise_ablation` (oracle acquisition + refined flow + temporal SVD + linearized steering, `curve=0, time=0`): `reward = 0.0` (`99/109`; fails `R13–R16` + pooled `blood`, `area`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected Role B's actual Harbor 0.28.0 trial directories directly:
- **Oracle:** `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-278-ieeetmi-latent-interpolation-learn-oracle/bme-278-ieeetmi-latent-interpola__3JiLaJW/`
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 74116ed120e22ee0d705d0ddcc7ad885638fd576bbe7bbf30a158efba47b68a2`, finished `2026-12-31T09:17:55Z` (after the latest task file mtime `2026-12-31T09:02:01Z`).
  - `verifier/results.json`: `109/109` checks passed across all 19 families (4 integrity + 16 hidden regimes × 6 metrics + 3 interface/determinism/resource invariants + 6 pooled SLAs), `elapsed_sec = 71.053`, `combined_peak_rss_mib = 1432.94`, reverse-order fresh-worker `max_abs_diff = 0.000e+00`.
- **Nop:** `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-278-ieeetmi-latent-interpolation-learn-nop/bme-278-ieeetmi-latent-interpola__3YwPgpF/`
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, matching `task_checksum: 74116ed120e22ee0d705d0ddcc7ad885638fd576bbe7bbf30a158efba47b68a2`.
  - `verifier/results.json`: `5/109` passed (`104/109` failed cleanly with `NotImplementedError: acquisition recovery`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **K-Space Forward Physics & Frequency/Phase Sign (`tests/phantom_gen.py` vs `CONTRACT.md`):** Verified exact match on native unshifted frequency `f(i) = i/64` (`i < 32`) / `(i-64)/64` (`i >= 32`), orthonormal 2D FFT (`norm="ortho"`), `exp(-2πi (f(v) dy + f(u) dx))`, stationary shot 0, `d0 + A sin(2πt/8 + φ)` bounds (`|d0| <= 4.45 <= 4.5`, `A <= 0.59 <= 0.6`), `sigma in [0.022, 0.043] ⊂ [0.015, 0.045]`, `p_out <= 0.0185 < 0.02`, and `sigma_out in [0.40, 0.58] ⊂ [0.3, 0.6]`.
2. **Float64 Scoring Formulas & Caps (`tests/grade.py` vs `CONTRACT.md`):** Verified exact match across all 6 metrics (`anchor`, `missing`, `edge`, `cine`, `blood`, `area`). For `edge`, `dx` `(12,8,64,63)` and `dy` `(12,8,63,64)` have identical element counts, so `sqrt(0.5*(mean(dx^2)+mean(dy^2)))` equals the exact RMS of concatenated forward x/y differences; for `cine`, `np.roll(E, -1, axis=1) - E` matches `E[(t+1) mod 8] - E[t]`; for `area`, `3.24` mm²/pixel (`1.8 × 1.8`) summed over the four exact `0..31`/`32..63` quadrants matches verbatim; all pooled and regime caps match with exact `<=` comparison.
3. **Locked Engine & SHA-256 Integrity (`tests/grade.py`, `tests/worker.py`, `tests/_locked_engine/` vs `environment/`):** Verified SHA-256 parity across all 6 frozen files in `FROZEN_SHA256` and all 5 engine files in `_locked_engine/`. Confirmed `LockedEngine.step_level` reproduces `models.py:Volume.upsample` identically in the parent process while isolating candidate execution over raw `float32` tensor pipes with read-only input checks and non-contiguous strided views.

---

## Decision

Zero real defects found. All hard gates (strict 2025–2026 paper + upstream repo grounding, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut & Round-0 baseline rejection, fair `>= 15%` oracle headroom, and verified native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) pass cleanly. **Approved `ready_for_luna` (score 96).**
