# Role B Blind Independent Verifier Report (`bme-232-naturebiotec-inferring-gene-regula`)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, calibrated, and verified the complete hidden verifier (`tests/test.sh` + `tests/verify_worker.py`) and all 9 wrong controls strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/transfer.py`, `environment/edges.py`, `environment/smoke.py`, `environment/LICENSE`, `authoring/.../PUBLIC-HANDOFF.md`) before ever inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Automated regex scan over `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title/author/venue/DOI/URL/username/hostname/shared-path/mirror leaks. The project copyright string appears solely in the verbatim required MIT `environment/LICENSE`.
- **Docker & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs offline on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity**: Confirmed genuine multiome single-target GRN atlas transfer and edge attribution system built directly on the upstream 3-layer ReLU MLP (`Net`), diagonal EWC retention (`EWC`), bipartite TF–RE motif normalized Laplacian (`graph`), and cosine-similarity TF–RE binding + exact uniform-order marginal attribution (`edges.network` / `edges.contributions`). Not a toy JSONL puzzle or generic `model.fit()` benchmark.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-232-naturebiotec-inferring-gene-regula/tests/`)
- **Files**: `tests/test.sh` (`chmod +x`) and `tests/verify_worker.py`. No separate `tests/Dockerfile`; executes cleanly inside Harbor 0.28.0's main container with `trap cleanup EXIT`, isolated temporary working directory, `torch.set_num_threads(1)`, no network dependency, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output even on candidate crashes/exceptions.
- **96 Mandatory Hidden Checks Across 16 Families**:
  1. `contract_prefix_and_isolation` (4 checks): Exact SHA-256 verification of immutable file prefixes up to `# EDIT BELOW` in `/workspace/transfer.py` and `/workspace/edges.py`, callable import check, and anti-bypass runtime verification that upstream `model`, `penalty`, and `network` are unmodified.
  2. `allocation_adversarial_exactness` (8 checks): Standalone verification of `edges.contributions(net, query)` on fresh `Net` instances never passed to `transfer.infer` across all dimensions `d = 4..11` with adversarial queries (all-zero row, single nonzero feature, large negative/positive values, nonzero biases), enforcing elementwise error `<= 2e-6`, efficiency axiom (`sum_j phi_j == f(x) - f(0)`), zero-row invariance, and query immutability.
  3. `boundary_and_invariants` (6 checks): Edge cases strictly inside the contract domain (`burst=0.0` + `smooth=0.0` + all-zero `motif`, `burst=1.0`, deterministic zero-probability HMM transitions, minimal single active row `n_act=1`, maximum domain `d=11, k=4, n=10` with 8 active rows), full input immutability checks, L1/Linf feasibility (`|z_j| <= 1+1e-8`, `||z||_1 <= k+1e-8`), and determinism / zero cross-gene state leakage (`A -> B -> A` repeat diff `<= 1e-12`).
  4. `regime_01` through `regime_12` (12 families × 6 checks = 72 checks; **1,536 freshly generated hidden genes**, 128 per regime):
     - `R01 balanced_multiome` (`d=6, k=2, n=6`, sticky HMM, moderate burst `0.18`)
     - `R02 sticky_scrambled` (`d=7, k=2, n=7`, scrambled `start`, `stay=0.93`)
     - `R03 high_amb_collinear` (**High-ambiguity group**, `d=8, k=3, n=5`, near-uniform HMM, strong TF–RE collinearity `rho=0.68`, dense motif)
     - `R04 severe_burst_damage` (`d=6, k=2, n=8`, `burst=0.38`, correlated `cov` `rho=0.75`)
     - `R05 isolated_motif_ewc` (`d=8, k=2, n=6`, isolated TF/RE nodes, block-zero HMM transitions, heterogeneous EWC precision)
     - `R06 high_amb_dropout_low_n` (**High-ambiguity group**, `d=7, k=3, n=3`, heavy 35% ATAC dropout, strong scrambled persistence)
     - `R07 high_amb_max_dim` (**High-ambiguity group**, `d=11, k=4, n=7`, full 5,280-candidate combinatorial shift & `2^11=2048` allocation masks)
     - `R08 strong_cov_cyclic` (`d=7, k=2, n=6`, strongly correlated heterogeneous `cov` `rho=0.93`, cyclic HMM drift)
     - `R09 dense_motif_antagonism` (`d=9, k=3, n=9`, dense motif `smooth=12.0` with mixed-sign direction coupling)
     - `R10 short_panel_switch` (`d=5, k=2, n=2`, minimum panel length, anti-diagonal state switching)
     - `R11 min_dim_relu_gating` (`d=4, k=1, n=4`, minimum dimension & sparsity, stronger ReLU gating)
     - `R12 long_nonstationary` (`d=10, k=3, n=10`, maximum panel length, alternating nonstationary `move[g]`, `burst=0.26`)
     Each gene enforces hard feasibility + exact allocation (`<= 2e-6`) + independent full-precision readout scoring (`Transfer`, `Binding`, `TF`, `RE`, `Expression`).
  5. `pooled_sla` (5 checks): Arithmetic mean of the 12 regime losses per readout against `[0.480, 0.498, 0.427, 0.438, 0.389]`.
  6. `resource_budget` (1 check): Peak RSS `<= 3072 MiB` (`3 GiB`).

## 3. Discrimination Control Matrix (Executed End-to-End via `/tests/test.sh`)

All 9 independent wrong/ablated/strong-competent controls scored **`0.0`**, while both the blind Role B exact-Bayes reference and the native Harbor `oracle` scored **`1.0` (`96/96`)**:

| Candidate | Reward | Checks Passed | Failed Families | Pooled `[Transfer, Binding, TF, RE, Expr]` | Runtime |
|---|---:|---:|---:|---|---:|
| **Harbor Native `oracle`** | **1.0** | **96/96** | **0** | **`[0.3007, 0.3566, 0.3223, 0.3577, 0.2402]`** | **7.77s** |
| **Role B Independent Bayes Ref** | **1.0** | **96/96** | **0** | **`[0.3007, 0.3566, 0.3223, 0.3577, 0.2402]`** | **14.37s** |
| Control 1: `nop` (Harbor & local) | 0.0 | 5/96 | 15 | incomplete (raises `NotImplementedError`) | 0.03s |
| Control 2: `standalone_bypass` (prefix tampered + MC alloc) | 0.0 | 4/96 | 16 | aborted on prefix + alloc hard checks | 0.39s |
| Control 3a: `decoupled_no_hmm` (identity perm) | 0.0 | 31/96 | 13 | `[1.0497, 1.0375, 1.3848, 1.4794, 0.9830]` | 12.84s |
| Control 3b: `decoupled_indep_hmm` (ignores `move`) | 0.0 | 95/96 | 1 | `[0.3681, 0.4309, 0.4328*, 0.4259, 0.3073]` | 13.68s |
| Control 3c: `decoupled_no_burst` (`burst=0`) | 0.0 | 61/96 | 12 | `[0.5559, 0.6208, 0.7465, 0.8077, 0.4803]` | 15.83s |
| Control 3d: `decoupled_no_motif` (`smooth=0`) | 0.0 | 94/96 | 1 | `[0.3988, 0.4895, 0.4370*, 0.4625*, 0.3210]` | 13.50s |
| Control 3e: `decoupled_no_cov` (diagonal `cov`) | 0.0 | 94/96 | 1 | `[0.4047, 0.4662, 0.4400*, 0.4938*, 0.3306]` | 14.92s |
| Control 4a: **`strong_exact_map`** (exact discrete posterior MAP) | **0.0** | **86/96** | **5** | `[0.4452, 0.5257*, 0.4897*, 0.5701*, 0.3348]` | 14.91s |
| Control 4b: **`strong_soft_em`** (soft FB-HMM EM + L-BFGS-B + exact Q/burst/alloc) | **0.0** | **66/96** | **12** | `[0.5928*, 0.6719*, 0.6406*, 0.6479*, 0.4888*]` | 55.46s |

`*` denotes pooled loss exceeding the contract cap. Both strong competent baselines (`strong_exact_map` and `strong_soft_em`) fail decisively across 3–5 pooled axes and 5–12 hidden families.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table
- **Harbor `oracle` job**: `bme-232-naturebiotec-inferring-gene-regula-oracle` -> `reward = 1.0`, `0` exceptions, total Harbor runtime `24s`, verifier wall time **`7.771s`** (`77.2×` margin vs `verifier.timeout_sec = 600.0`), peak RSS `534.1 MiB` (`< 3072 MiB`).
- **Harbor `nop` job**: `bme-232-naturebiotec-inferring-gene-regula-nop` -> `reward = 0.0`, `0` exceptions, total Harbor runtime `14s`, verifier wall time `0.033s`.

| Readout Axis | Pooled Cap | Harbor Oracle | Oracle Headroom | Min Per-Regime Headroom | `strong_exact_map` | `strong_soft_em` |
|---|---:|---:|---:|---:|---:|---:|
| Transfer | 0.480 | 0.3007 | **+37.4%** | +36.0% (R03) | 0.4452 (+7.2%) | 0.5928 (-23.5%) |
| Binding | 0.498 | 0.3566 | **+28.4%** | +29.5% (R02, R03) | 0.5257 (-5.6%) | 0.6719 (-34.9%) |
| TF Edges | 0.427 | 0.3223 | **+24.5%** | +31.0% (R03) | 0.4897 (-14.7%) | 0.6406 (-50.0%) |
| RE Edges | 0.438 | 0.3577 | **+18.3%** | +31.5% (R10) | 0.5701 (-30.2%) | 0.6479 (-47.9%) |
| Expression | 0.389 | 0.2402 | **+38.3%** | +33.4% (R03) | 0.3348 (+13.9%) | 0.4888 (-25.6%) |

- Minimum oracle headroom across **all 65 continuous SLAs** (5 pooled + 60 per-regime): **`+18.33%`** (strictly `>= 15%` everywhere, with binding pooled axes RE `+18.3%` and TF `+24.5%` in the target sweet spot).
- Note on blind diagnostic: During initial Harbor oracle run, a single artificial boundary test (`n_act=0`, identically zero `direction` matrix violating unit-amplitude calibration and positive-denominator assumptions in `CONTRACT.md`) tripped an empty reshape in `solution/fit.py` while all 95/95 valid checks passed bit-identically; replacing it with the valid minimal active-row boundary (`n_act=1`) yielded `96/96` (`reward=1.0`).
