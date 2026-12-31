# Role C Independent Engineering, Real-Systems & Anonymity Audit · Round 1

- **Task ID**: `bme-221-neurips-thd-bar-topology-hierarchi`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Round**: `1` (post-Round-0 escalation against archived `gpt-6.2-sol medium` winner)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Evidence Verified on Disk | Status |
|---|---|---|
| Publication Year (`2025` or `2026`) | `seed_spec.json`: `pub_year = 2025` (NeurIPS 2025: *"THD-BAR: Topology Hierarchical Derived Brain Autoregressive Modeling for EEG Generic Representations"*) | PASS |
| `paper.pdf` valid PDF on disk | `file -L paper.pdf` -> `PDF document, version 1.5` (`%PDF-1.5`, 25 pages) | PASS |
| `paper.txt` (`>= 14,000` chars) on disk | `wc -c paper.txt` -> `85,804` bytes, verified full paper text header & abstract | PASS |
| `PROVENANCE.md` section/equation -> repo mapping | Explicitly maps §2.1 / App. D Fig. 9, §2.2 Eqs. 1–2 / Fig. 3 / Algs. 1–2, §2.2 Eq. 3 / §3.2 / §4 Figs. 7–8, §2.3 Eqs. 4–5 / Fig. 4, and §2.4 Eq. 6 to `model/standard_1020_chorder.py`, `model/norm_ms_quantizer.py`, `dataset4BAR_mix.py`, `model/model_msvq_wo_ema.py`, `model/model_GPT4BAR_mix.py`, with SHA-256 fingerprints and Round 1 extension scope | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` -> `a7d86eb307b7f8f1df1884a31910b27e68effdfb` (`origin https://github.com/thdbar/thd-bar`), exact match to `seed_spec.json` | PASS |
| Substantive upstream code on critical execution path | `environment/model/standard_1020_chorder.py` exact-matches `103/103` (100.0%) non-empty lines from upstream `model/standard_1020_chorder.py`; `environment/model/norm_ms_quantizer.py` exact-matches `68/91` (74.7%) non-empty lines from upstream `model/norm_ms_quantizer.py` (`Phi`, `NormMSVectorQuantizer`, `group_chans_by_mean`, `expand_chans_by_copy`); verified immutable via exact SHA-256 checks in `tests/ref_model.py` and `ctrl2_standalone_bypass == 0.0` | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-visible provenance scan** (`instruction.md`, `environment/**`, `task.toml`, and `tests/**`): `0` hits for paper title, acronym (`THD-BAR`/`thdbar`), author names (`Wenchao Yang`, `Weidong Yan`, `Wenkang Liu`, `Yulan Ma`, `Yang Li`), venue (`NeurIPS`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab/HTTP URLs, commit SHA (`a7d86eb3`), or task seed identifiers (`bme-221`, `bme25`). No task-root `README.md` exists.
- **Local infrastructure & mirror scan** (entire `tasks/bme-221-neurips-thd-bar-topology-hierarchi/`): `0` hits for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, or `modelscope`.
- **`task.toml` metadata & schema check**: `author_name = "BME-Bench"`, `category = "T01_BSP"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation**: Grounded directly in the 90-channel standard 10-20 5-scale spatial EEG hierarchy (`ch_nums = [1, 3, 12, 36, 90]`, 142 tree nodes) and center-tap residual `Phi(6, 0.5)` multiscale dequantizer. Solvers must perform coupled online causal Bayesian inference across:
  1. 5-level hierarchical neural source tokens with root/zone temporal Markov transitions,
  2. Discrete switching pickup interference `field[u]`,
  3. Per-electrode 3-axis monitor coupling gains `g[i]` subject to unknown per-recording reset rate `h in [0.02, 0.12]` and drift `s in [0.03, 0.07]` during extended low-OOB monitor blocks,
  4. Heavy-tailed impulsive contact artifacts (`95 µV`, unknown rate `p in [0.05, 0.12]`), and
  5. Calibrated posterior node marginals `P (142, 5)` and expected rhythm amplitudes `A (90, 3)` satisfying exact Jensen lower and triangle upper physical bounds even across rotating zone outages and `M=0` telemetry loss.
- **Container & Determinism**: `environment/Dockerfile` builds cleanly from authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, executes 100% offline deterministically on CPU (`gpus = 0`), and uses `1,081,812 KiB` (`1.03 GiB <= 3.00 GiB`) peak RSS in Harbor.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Gate (PASS)

- **No Algorithm Leakage / Non-Triviality**: `environment/CONTRACT.md` specifies the generative/sensor equations, interface invariants, missing-zone conditional expectations, innovation/conforming split, and all 30 ceilings cleanly without leaking closed-form inference recipes. Not a self-fuzzable puzzle or self-certifiable convex KKT problem.
- **Solution Integrity**: `solution/solve.sh` only strips lines after `# Editable streaming encoder` and appends `solution/encoder.inc` (222-line deterministic NumPy streaming Bayesian filter); `0` references to `/tests/` or verifier internals.
- **Control Discrimination Matrix** (verified against `authoring/.../b-controls/r1_results/summary.json` and per-control `results.json`):
  - `ctrl1_nop`: **`0.0`** (`6/24` passed)
  - `ctrl2_standalone_bypass`: **`0.0`** (`5/24` passed; rejected by `F1:immutable_fixed_prefix` and `F2` non-`nn.Module`)
  - `ctrl3_decoupled_naive`: **`0.0`** (`22/52` passed; fails `30/30` SLA ceilings)
  - `ctrl4_strong_competent_baseline` (Huber-IRLS + OOB Schur-complement Kalman tracker with Bayesian reset gate + exact 1875-state HMM + exact 5-level tree BP + exact amplitude `A`, decoupled from discrete tree likelihood): **`0.0`** (`45/52` passed; fails **7 checks across 3 hidden regimes + Pooled**: `drift_L=2.194>2.10`, `reseating_L=2.765>2.145`, `reseating_F=0.244>0.217`, `combined_L=2.951>2.21`, `combined_F=0.275>0.253`, `pooled_L=2.423>2.07`, `pooled_F=0.222>0.218`)
  - `ctrl5_r0_winner_archived` (Round 0 `gpt-6.2-sol medium` winning solver): **`0.0`** (`27/52` passed; fails `25/30` SLA ceilings across all 4 regimes + Pooled)
  - `ctrl6_role_a_strong_baseline`: **`0.0`** (`50/52` passed; fails `drift_L=2.335>2.10`, `pooled_L=2.155>2.07`)
  - `ref_blind_bayes` (Role B independent blind Bayesian reference): **`1.0`** (`52/52` passed, min headroom `16.04%` on `combined_I`)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Redundant Re-Run Required)

Receipts verified directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-221-neurips-thd-bar-topology-hierarchi-{oracle,nop}` (timestamps `14:56–14:57`, strictly newer than all task/test edits `<= 14:38`):

| Run | Trial Dir | `reward.txt` | `exception_info` | `verifier/results.json` | Elapsed / Budget | Peak RSS / Limit |
|---|---|---:|---|---|---|---|
| **Harbor Oracle** | `bme-221-neurips-thd-bar-topology__89w3PL4` | **`1.0`** | `null` | `52 / 52` passed across all 7 families (`F1..F7`) | `116.42s / 600.0s` (`5.15×` margin) | `1,081,812 / 3,145,728 KiB` (`1.03 GiB`) |
| **Harbor Nop** | `bme-221-neurips-thd-bar-topology__3d8Saxf` | **`0.0`** | `null` | `6 / 24` passed (`NotImplementedError` on `F2`) | `2.79s / 600.0s` | n/a |

- **Oracle Headroom**: Across all 30 continuous SLA ceilings, Harbor Oracle achieves **`17.56%`** minimum headroom (`combined_I`: `0.493017 <= 0.598`) up to **`38.22%`** (`reseating_A`: `5.158947 <= 8.35`), exceeding the `>= 15%` fairness requirement with tight alignment to Role B's independent blind reference (`16.04%` min headroom).

---

## 6. Direct Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Physical inequalities & decoder consistency (`tests/ref_model.py:check_physical_output` vs `CONTRACT.md`)**:
   - Verified SHA-256 constants in `ref_model.py` match `environment/model/__init__.py` (`e3b0c442...`), `standard_1020_chorder.py` (`f12c6b56...`), and the exact `4,768`-byte fixed prefix of `norm_ms_quantizer.py` (`1b1b2edb...`) byte-for-byte.
   - Confirmed `compute_contribs(book, kernels)` (`0.5 * (book + book @ kernels[s].T)`) matches both `CONTRACT.md` (`(b + kernels[s] b)/2` with output dim before input dim) and `Phi(6, 0.5)` center-tap convolution, and that Jensen lower bound (`D_amp - A <= 1e-6`), triangle upper bound (`A - U <= 1e-6`), `P in [0, 1 + 1e-9]`, `|sum(P,1) - 1| <= 1e-7`, and `A in [0, 100]` match `CONTRACT.md` exactly.
2. **Missing-zone conditional expectations for `W`, `A`, `O` (`tests/run_verifier.py:score_recording` vs `CONTRACT.md`)**:
   - Confirmed `O` builds `q` starting from point mass at `z_start` (immediately before the uninterrupted run of absence, `0` at startup), multiplying chronologically by `zone_p[k, root_tau, :, :]`, and averaging over current root via `global_p[prev_root, :]` *only* on the final packet `tau == t` when `M == 0`, scoring `1 + p·p - 2 q·p`.
   - Confirmed `W` and `A` on fully missing zones weight the 625 sub-root paths `(z, a, b, c)` by `Q[z] * lp[v2-4][z,a] * lp[v3-4][a,b] * lp[v4-4][b,c]` conditioned on `root_t` and `prev_zones[k]`, with axis order matching `C_sub` 1-to-1.
3. **Local contrast `L`, Innovation/Conforming split (`I`/`F`), and 30 ceilings (`tests/workloads.py` & `run_verifier.py` vs `CONTRACT.md`)**:
   - Confirmed `R` subtracts the full within-group mean at scale 2 (`S2_CHANS`, 12 groups) and averages `sum(R^2)/2` over received packet/electrode pairs only; `I` vs `F` uses `argmax(local_p[v-4, par_val, :])` (first maximizer) over all nodes `4..141` including unmeasured branches; pure-Python check verified `make_bank` orthogonality (`B @ B.T = 100 I_6` to `< 1e-10`) even for near-Nyquist carriers `(95, 97, 99)` and `(1, 49, 99)` Hz; all 30 ceilings in `workloads.py:CEILINGS` match `CONTRACT.md` identically.

---

## Final Decision

All hard-reject gates pass with zero defects (`score = 96`). Approving **`ready_for_luna`**.
