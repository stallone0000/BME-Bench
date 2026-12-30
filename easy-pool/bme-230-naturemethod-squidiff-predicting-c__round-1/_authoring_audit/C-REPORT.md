# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-230-naturemethod-squidiff-predicting-c`

- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects**: `0`
- **Audited Task Directory**: [`tasks/bme-230-naturemethod-squidiff-predicting-c`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c)
- **Authoring Directory**: [`authoring/bme-230-naturemethod-squidiff-predicting-c`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c)

---

## 1. Strict 2025–2026 Paper & Official Repository Grounding — PASS

| Criterion | Verified Evidence | Status |
|---|---|---|
| Publication Year | [`seed_spec.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/seed_spec.json): `pub_year = 2025`, *Nature Methods*, DOI `10.1038/s41592-025-02877-y` | PASS |
| Full-Text Paper PDF | [`paper.pdf`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/paper.pdf) resolves to a valid 38-page PDF v1.5 (`29,097,569` bytes) | PASS |
| Full-Text Paper Text | [`paper.txt`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/paper.txt) exists on disk with **`101,231` bytes** (`>= 14,000` required) | PASS |
| Provenance Mapping | [`PROVENANCE.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/PROVENANCE.md) maps specific paper figures/methods/equations (Diffusion process p.19, Semantic encoder p.20, Reverse process Eq.(1) pp.19–20, Stochastic encoder p.21, Interpolation Fig.1E–G/2A–F/4E–I) to upstream files (`Squidiff/diffusion.py`, `Squidiff/MLPModel.py`, `Squidiff/nn.py`, `sample_squidiff.py`, `Squidiff/respace.py`) and clearly documents Round 1 assay extensions | PASS |
| Upstream Repo & SHA | `git -C upstream-repo rev-parse HEAD` == `abdfc27d84947dcccd745d1067c0840a41d32eb8` (`https://github.com/siyuh/squidiff`), exact match to `seed_spec.json` | PASS |
| Critical-Path Code Integration | Direct line-overlap check shows [`environment/network.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/environment/network.py) shares **86.2%** (100/116 lines) with `upstream-repo/Squidiff/MLPModel.py` (plus `timestep_embedding` from `nn.py`), and [`environment/diffusion.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/environment/diffusion.py) shares **97.1%** (203/209 lines) with `upstream-repo/Squidiff/diffusion.py`. `candidate_runner.py` hooks verify execution of `model.encoder.forward`, `model.forward`, `ddim_reverse_sample` (indices 0–11), and `ddim_sample` (indices 0–12) on every batch; `ctrl2_standalone_bypass` fails (`reward = 0.0`, `7/53` checks). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — PASS

- **Full-tree regex sweep of `tasks/bme-230-naturemethod-squidiff-predicting-c/`**: **0 matches** for paper title (`squidiff`), authors (`siyu`, `tavakol`, `azizilab`), venue (`nature method`), DOIs (`10.1038`, `10.1101`, `doi.org`), arXiv/bioRxiv, GitHub/GitLab or any `http://`/`https://` URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary archive metadata ([`environment/frozen.npz`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/environment/frozen.npz))**: Zip comment is empty (`b''`), and all 50 weight tensor entries have scrubbed timestamps `(1980, 1, 1, 0, 0, 0)`.
- **Task manifest ([`task.toml`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/task.toml))**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Authentic Biomedical Engineering Computation**: Executes the real upstream single-cell transcriptomic diffusion architecture (`MLPModel`, `EncoderMLPModel`, `GaussianDiffusion`, deterministic DDIM reverse ODE inversion + forward DDIM maturation trajectory reconstruction in `log(1 + normalized abundance)` units) with trained weights in `frozen.npz`, tightly coupled to a multi-well longitudinal pooled-transcript + dual-color pulse-reader + metered medium-supply + handover-bijection probabilistic inverse system. Not an offline stdin/stdout JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Runtime ([`environment/Dockerfile`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/environment/Dockerfile))**:
  - Uses authorized base image `bmebench-base-compbio-gpu:arm64` (verified present locally).
  - Keeps default `root` user, sets deterministic 2-thread CPU env vars (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and stages read-only integrity copies under `/opt/panel/`.
  - Runs 100% offline deterministically on CPU (`gpus = 0`, bitwise-identical replay verified).
  - Measured peak RSS is **`1091.7 MiB`**, well within both the `2048 MiB` contract limit and the `<= 3 GiB` RAM+VRAM audit cap.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit — PASS

- **No Self-Fuzzable Shortcut / No Recipe Leakage**: [`environment/CONTRACT.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/environment/CONTRACT.md) defines the generative physical law, calibration protocol, hard invariants, and conditional expected-loss formulas cleanly without leaking algorithmic implementation recipes (such as Tucker-factorized `22^3 × 3 × R` tensor contraction or exact sparse bitmask permanent marginalization via log-partition differentiation / forward-backward DP).
- **Oracle Cleanliness**: [`solution/solve.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/solution/solve.sh) only populates the three `NotImplementedError` method bodies (`trajectory_codes`, `atlas`, `resolve`), never accesses `/tests/` or `/opt/panel/`, and agrees with Role B's independently implemented NumPy `reference.py` solver across all 35 exact conditional score ratios at `1.000000`.
- **Fairness & Oracle Headroom**:
  - Every tested requirement (atlas tol `2e-4`, probability sum tol `1e-5`, meter conservation tol `1e-5`, bitwise determinism, input immutability, execution hooks, and all 5 conditional score ratios `<= 1.24` pooled / `<= 1.30` per regime) is explicitly stated in `instruction.md` + `CONTRACT.md`.
  - Oracle headroom: **`19.35%`** pooled (`1.000000` vs `1.24`) and **`23.08%`** per regime (`1.000000` vs `1.30`), both exceeding the `>= 15%` requirement.
  - Timing margins: `45.34s` total verify vs `600s` verifier timeout (`13.2×`); `29.60s` worker wall vs `400s` worker limit (`13.5×`); zero flaky microbenchmarks.
- **Role B Wrong-Control Discrimination Verified** (inspected [`b-controls/results_r1/summary.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/b-controls/results_r1/summary.json) and individual control `results.json`/`reward.txt`):
  - `ctrl1_nop`: `reward = 0.0` (`4/5`, fails `runtime`)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`7/53`, fails `runtime`, `boundary_edge`, all 6 regimes, `pooled_sla`)
  - `ctrl3_decoupled_static_naive`: `reward = 0.0` (`19/53`, fails all 6 regimes + `pooled_sla`, pooled ratios `1.564–2.671`)
  - `ctrl4_strong_meanfield` (genuinely competent coupled macro-HMM + 5-iter CAVI + exact permanent + exact meter conservation): `reward = 0.0` (`41/53`, fails `supply_crunch_Z_normalization`, `pooled_xor_reversals`, `full_scale_coupled_plate`, and `pooled_sla` with `Activity=1.342`, `Capture=1.242`, `State=1.252`)
  - `ctrl5_strong_exact_hmm_map`: `reward = 0.0` (`52/53`, fails `handover_bijection_ambiguity`)
  - `ctrl6_strong_exact_hmm_sinkhorn`: `reward = 0.0` (`52/53`, fails `handover_bijection_ambiguity`)
  - `ctrl7_round0_winner` (archived Round-0 winning solver): `reward = 0.0` (`8/53`, fails `runtime`, `boundary_edge`, all 6 regimes, `pooled_sla`)

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Timestamps verified: latest file modification in `tasks/.../tests/` was `2026-12-30 20:44:11`, strictly prior to both Harbor runs (`20:48:49` and `20:49:24`).

- **Oracle Run** ([`result.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-230-naturemethod-squidiff-predicting-c-oracle/bme-230-naturemethod-squidiff-pr__izkFPeq/result.json), [`results.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-230-naturemethod-squidiff-predicting-c-oracle/bme-230-naturemethod-squidiff-pr__izkFPeq/verifier/results.json)):
  - `verifier/reward.txt`: **`1.0`** (`reward_valid: true`)
  - `exception_info`: `null`
  - `counts`: **`53 / 53` passed (`0` failed)** across all 10 families (`integrity`, `runtime`, `boundary_edge`, 6 scored regimes, `pooled_sla`)
  - All 35 regime & pooled ratios: `1.000000`
  - `total_verify_sec = 45.34s`, `reference_sec = 14.84s`, `worker_wall_sec = 29.60s`, `peak_rss_mib = 1091.7 MiB`
- **NOP Run** ([`result.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-230-naturemethod-squidiff-predicting-c-nop/bme-230-naturemethod-squidiff-pr__YzZC2SX/result.json), [`results.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-230-naturemethod-squidiff-predicting-c-nop/bme-230-naturemethod-squidiff-pr__YzZC2SX/verifier/results.json)):
  - `verifier/reward.txt`: **`0.0`**
  - `exception_info`: `null`
  - `counts`: `4 / 5` passed (4 static integrity checks passed; worker failed on `NotImplementedError`)

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS

1. **Execution Hooks ([`tests/candidate_runner.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/candidate_runner.py))**: Confirmed fair row-count aggregation (`encoder_rows >= 6*N`, `rev_rows[0..11] >= 3*N`, `fwd_rows[0..12] >= 33*N`, `net_rows[40j] >= 36*N` for `j=0..11` and `net_rows[480] >= 33*N`) that accepts both batched and looped valid implementations, while enforcing CPU `int64` timestep tensors, `z_mod`, and default deterministic sampler arguments per `CONTRACT.md`.
2. **Exact Coupled HMM & Residue Indexing ([`tests/reference.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/reference.py))**: Verified `_compute_inv_Z`, `_forward_step`, `_backward_step`, and `permanent_marginals_log` against `CONTRACT.md` dynamics (`d_c = 2p + v`, `b(d) = 4v_0 + 2v_1 + v_2`, `h = s_m mod 2`, `1{r + a(d) <= Q}`, `Z(t, r, m, s)` normalization, and `pulse[pi(n), t, :]` during `window[t] == 1`). Confirmed independent agreement with Role A's PyTorch oracle to `1.000000` on all 35 score ratios.
3. **Conditional Expected Loss Formulas & Regime Contract Compliance ([`tests/reference.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/reference.py), [`tests/regimes.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/regimes.py))**: Verified all 5 conditional losses (`Expression`, `Phase` CRPS over `k=0..9`, `Activity` Brier, `Capture` Brier averaged over `(N, T)` only, and `State` floored NLL with `1e-12`) match `CONTRACT.md` verbatim. Verified all 3 edge batches and 6 scored regimes obey every contract guarantee (`N<=12`, `T<=10`, `K<=24`, `Q<=10`, single contiguous `window`, routing degree `<= 4`, final visit metered, exact dtypes).
