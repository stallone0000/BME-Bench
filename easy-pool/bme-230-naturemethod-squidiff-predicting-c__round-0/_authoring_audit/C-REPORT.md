# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-230-naturemethod-squidiff-predicting-c`

- **Verdict**: `ready_for_luna` (**PASS**)
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Task ID / Theme / Stack**: `bme-230-naturemethod-squidiff-predicting-c` / `T05_CSB` / `compbio-gpu` (runs deterministically on CPU, `gpus = 0`)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2025`, *Nature Methods*, DOI `10.1038/s41592-025-02877-y`. |
| `paper.pdf` & `paper.txt` (`>= 14,000` chars) | **PASS** | `paper.pdf` is a valid 32-page PDF 1.5 document; `paper.txt` is `101,231` bytes. |
| `PROVENANCE.md` concrete mapping | **PASS** | Maps Fig. 1A–G, Fig. 2A–F, Fig. 4E–I, Methods pp. 19–21, and Eq. (1) directly to `Squidiff/diffusion.py`, `Squidiff/MLPModel.py`, `Squidiff/nn.py`, `Squidiff/respace.py`, `sample_squidiff.py`, and `Squidiff/scrna_datasets.py`, explicitly noting benchmark extensions. |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` verified `abdfc27d84947dcccd745d1067c0840a41d32eb8` matching `seed_spec.json` and `PROVENANCE.md`. |
| Critical-path upstream code integration | **PASS** | `environment/network.py` preserves upstream `timestep_embedding`, `TimestepBlock`, `MLPBlock`, `TimestepEmbedSequential`, `MLPModel`, and `EncoderMLPModel` (with trained weights in `frozen.npz`, 50 tensors); `environment/diffusion.py` preserves upstream `GaussianDiffusion`, `p_mean_variance`, `_predict_xstart_from_eps`, `_predict_eps_from_xstart`, `ddim_sample`, `ddim_reverse_sample`, and `_extract_into_tensor`. Enforced by AST structural lock + runtime hooks (`control_2_standalone_bypass` scored `0.0`, 6/26). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-visible & task-root scan (`tasks/bme-230-naturemethod-squidiff-predicting-c/`)**:
  - Regex scan across `instruction.md`, `task.toml`, `environment/**`, `tests/**`, and `solution/**` found **0** leaks of paper title, author names, affiliations, venue, DOI, bioRxiv/arXiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs.
- **Binary metadata check (`environment/frozen.npz`)**:
  - All 50 `.npy` members have normalized ZIP timestamps `(1980, 1, 1, 0, 0, 0)`, empty comments, and zero leaked strings.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `category = "T05_CSB"`, no `[verifier.environment]`, `verifier.timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Genuine Biomedical Systems Computation**:
  - Combines deterministic DDIM inversion and conditional semantic-trajectory reconstruction (using the real upstream single-cell diffusion architecture and frozen weights) with exact offline Bayesian smoothing over a coupled 31,944-state (`22 × 22 × 22 × 3`) factorial HMM modeling longitudinal pooled single-cell marker counts with switching capture modes, ambient background, and partial/rotating gene panels.
  - Neither a stdin/stdout puzzle nor a black-box `model.fit()` wrapper.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and snapshots immutable references into `/opt/panel/`.
  - Runs 100% offline and bit-deterministically on CPU within `608.43 MiB` peak RSS (`<= 3072 MiB` budget) and `29.79s` total verify time (`20.1×` margin under `600.0s` verifier timeout).
- **Oracle Cleanliness (`solution/solve.sh`)**:
  - Only fills the three `NotImplementedError` method bodies (`EncoderMLPModel.trajectory_codes`, `GaussianDiffusion.atlas`, `GaussianDiffusion.resolve`) using Kronecker/tensor-factored forward-backward propagation; never accesses `/tests/` or `/opt/panel/`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **No Recipe Leak**: `environment/CONTRACT.md` specifies the interface, atlas calibration convention, probabilistic observation/transition model, and exact scoring rules without leaking the Kronecker-factored forward-backward algorithm.
- **Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Atlas calibration & hook checks (`tests/workloads.py:reference_atlas`, `tests/worker.py`, `tests/grader.py`)**: Verified `ddim_reverse_sample` uses compressed `int64` indices `0..11` (no transition out of index 12), `ddim_sample` uses `12..0` (including `j=0` clean boundary), `MLPModel.forward` receives `40*j` `int64` times with `z_mod`, `clip_denoised=False`, `eta=0.0`. Oracle max abs error is `9.54e-7` vs `0.0002` limit (`>200×` margin). Both positional and keyword argument bindings are safely handled by `worker.py` hooks.
  2. **Visit-0 timing & state indexing (`tests/workloads.py:generate_regime`)**: Confirmed visit `t=0` transitions via `step[0]` and `switch[0]` from `prior` and `initial` before Poisson count emission, and state index `2p+v` (`sc // 2`, `sc % 2`) matches `CONTRACT.md` verbatim.
  3. **All 5 loss formulas & thresholds (`tests/grader.py:compute_losses`, `tests/workloads.py`)**: Verified exact match with `CONTRACT.md` for Expression MAE (all 24 genes), Phase RPS (`j=0..9`, unnormalized by 10), Activity Brier, Capture squared error (unnormalized by 3), State NLL (`max(1e-9, P[p,v])`), probability sum tolerance (`1e-5`), and every pooled/per-regime cutoff (`<=`).
- **Oracle Headroom (`>= 15%` required on all continuous metrics)**:
  - Pooled: Expression `+24.7%` (`0.0602` vs `0.080`), Phase `+24.6%` (`0.2941` vs `0.390`), Activity `+24.4%` (`0.1105` vs `0.146`), Capture `+31.1%` (`0.0685` vs `0.0995`), State `+16.1%` (`1.0987` vs `1.31`).
  - Per-regime worst case: `+23.7%` to `+40.5%` headroom across all 5 metrics.
- **Control Discrimination (`b-controls/results/*.json`)**:
  - `control_1_nop`: `reward = 0.0` (`4/5`).
  - `control_2_standalone_bypass`: `reward = 0.0` (`6/26`, fails all 3 boundary + 12 regimes across 6 families + 5 pooled).
  - `control_3_decoupled_static`: `reward = 0.0` (`9/26`, fails 12/12 regimes across all 6 families + 5/5 pooled).
  - `control_4_strong_mfvi` (exact atlas + 20-sweep damped factorial HMM MFVI): `reward = 0.0` (`11/26`, fails 11/12 regimes across all 6 hidden families + 4/5 pooled SLAs).
  - `control_5_strong_fwd_exact` (exact atlas + exact 31,944-state forward-only filter): `reward = 0.0` (`16/26`, fails 5/12 regimes across 3 hidden families + 5/5 pooled SLAs).
  - `blind_exact_oracle`: `reward = 1.0` (`26/26`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

- **Oracle (`bme-230-naturemethod-squidiff-predicting-c-oracle/bme-230-naturemethod-squidiff-pr__CnYHnF5`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `agent_info.name: "oracle"`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `26/26` passed (`0` failed) across all 10 families (`static_integrity`, `resource_budget`, `boundary_invariants`, 6 assay families, `pooled_sla`); `worker_wall_sec = 26.02s`, `total_sec = 29.79s`, `peak_rss_mib = 608.43 MiB`.
- **Nop (`bme-230-naturemethod-squidiff-predicting-c-nop/bme-230-naturemethod-squidiff-pr__DhuaxBj`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `agent_info.name: "nop"`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `4/5` passed (`worker_execution` failed cleanly on `NotImplementedError` in `total_sec = 4.684s`).

---

## 6. Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, discrimination, and Harbor receipt gates pass with zero defects. Approved as `ready_for_luna` (`score = 96`).
