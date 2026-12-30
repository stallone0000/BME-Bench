# Role B · Round 2 Independent Blind Verification Report

- **Task ID**: `bme-232-naturebiotec-inferring-gene-regula`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`)
- **Status**: `ready_for_c`

---

## 1. Strict Blind Pre-Check & Authenticity Audit

All agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited prior to inspecting any file under `solution/`:

1. **Public Handoff SHA-256 Match**: All 8 hashes in `PUBLIC-HANDOFF.md` verified exact.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venue names, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. The project-only copyright holder appears solely in the verbatim required MIT notice (`environment/LICENSE`).
3. **Environment & Dockerfile Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `PYTHONDONTWRITEBYTECODE=1` and `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, with no compose override or network dependency.
4. **Real-BME-Systems Authenticity**: Rooted directly in the upstream single-target multiome GRN PyTorch architecture (`Net`, `EWC`, normalized TF–RE motif `graph` Laplacian, `cosine_similarity_0`, and `network` binding/edge extraction). Requires coupled sequential Bayesian filtering across six causal releases (EWC + motif Laplacian prior, binding-feedback exposure shifts, two-stage exposure-dependent chamber carryover, scrambled triplet registration HMM with exact-zero RE dropout masking, coupled polarity Markov chain, two-triplet cross-release correlated delayed upstream echo, shared burst damage) plus exact Shapley signed attributions on the real PyTorch `Net`.
5. **Contract Consistency**: `CONTRACT.md` specifies unambiguous shapes, domains (`4 <= d <= 11`, `1 <= k <= 4`, `2 <= n <= 10`), observation equations, unused-field rules, tolerances (`1e-12`, `1e-10`, `2e-6`, `2e-5`, `1e-8`), resource limits (`<= 3072 MiB` RSS, `<= 580s` worker / `600s` outer timeout, 1 PyTorch thread), and all 25 SLA ceilings (4 regimes × 5 readouts + Pooled × 5 readouts).

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

Written completely from scratch from `CONTRACT.md` (replacing any prior verifier artifacts) into `tests/test.sh` and `tests/verifier.py`, organized into **8 distinct hidden families** (`62` mandatory cases total):

1. **`F1_integrity_and_antibypass` (7 cases)**:
   - Verbatim SHA-256 verification of pre-`# EDIT BELOW` prefixes of `transfer.py` (2008 B) and `edges.py` (526 B).
   - Static AST audit banning subprocess/network/filesystem/introspection/verifier-path access.
   - Numerical preservation of supplied `transfer.model` (`< 1e-12`), `edges.network` binding (`< 1e-12`), and `transfer.penalty` (`< 1e-10`) across `d in {4, 5, 7, 11}`, including isolated motif nodes and `smooth = 0.0`.
   - Dynamic anti-bypass sensitivity check confirming `transfer.infer` genuinely depends on network `direction` and paired `(y, echo)` observations.
2. **`F2_shapley_contributions` (9 cases)**:
   - Independent exact vectorized subset-difference Shapley evaluator tested across all `d in {4, 5, 6, 7, 8, 9, 10, 11}` plus a dead-ReLU/zero-weight corner network, with zero rows, single-feature rows, sparse negative rows, and dense rows. Enforces elementwise error `<= 2e-6`, efficiency row-sum error `<= 2e-5`, and read-only immutability of both `query` and `net` parameters.
3. **`F3_causality_determinism_invariance` (4 cases)**:
   - Fresh-state reproducibility (`<= 1e-12`) across intervening and early-terminated streams.
   - Interleaved two-stream execution (`A0, B0, A1, B1, ..., A5, B5`) verifying zero cross-stream state leakage (`<= 1e-12`).
   - Exact read-only byte immutability of all input arrays in `case`.
   - Unused-field invariance (`<= 1e-12`): perturbing `bridge/programs/drive/bias/alternate` at `epoch=0`, `start/programs/drive/bias/alternate` at `epoch=1`, and `start` at `epoch>=2`.
4. **`F4_boundary_and_domain_extremes` (6 cases)**:
   - Full domain corners & parameter extremes: `(d=4, k=1, n=2)` with 1 active direction row, `retain/alternate` at `{0, 1}`, `burst=0`, `keep=0`, deterministic zero-entry registration transitions, all-zero `motif`, `smooth=0`; `(d=4, k=4, n=2)` with 8 active rows, `burst=1`, `keep=1`, duplicate `programs[1]==programs[2]`, 100% RE dropout; `(d=5, k=2, n=[2,5,10,3,7,2])` with `|rho| in [0.985, 0.995]` and extreme `±40` observations; `(d=7, k=3, n=4)`; `(d=11, k=1, n=10)`; and `(d=11, k=4, n=2)`.
5. **`F5_regime1_carryover_echo_burst` (7 cases; 1,280 streams, 7,680 commitments)**:
   - `d=4, k=1, n=5`, high outlet carryover (`b in [0.72, 0.92]`), strong `alternate` retention contrast, `burst=0.32`, strong cross-channel correlation `|rho| in [0.96, 0.992]`, `noise_std=0.68`. Audits hard bounds & exact Shapley on all 7,680 commitments plus all 5 Regime 1 SLA ceilings.
6. **`F6_regime2_registration_polarity_exposure` (7 cases; 1,280 streams, 7,680 commitments)**:
   - Odd `d=5, k=1, n=5`, heavy RE dropout (`35%–55%`), strong `RE | TF` conditional law, high polarity persistence (`keep in [0.90, 0.98]`, `shift/tap_shift std=1.25`), strong binding-feedback `drive` (`std=3.4`), `noise_std=0.59`.
7. **`F7_regime3_prior_reassignment_sharp_echo` (7 cases; 1,280 streams, 7,680 commitments)**:
   - `d=4, k=1, n=5`, strong EWC + motif Laplacian prior (`precision in [0.4, 2.4]`, `smooth in [0.8, 2.6]`), signed TF/RE exposure permutations, sharp echo cancellation, `noise_std=0.52`.
8. **`F8_regime4_coupled_multimechanism_and_pooled` (15 cases; 1,280 streams, 7,680 commitments + Pooled + Resources)**:
   - `d=5, k=1, n=[2, 5, 5, 5, 5, 5]` (starts at `n=2` so both epoch-0 echoes cross into epoch 1), all mechanisms active simultaneously (`noise_std=0.37`). Enforces all 5 Regime 4 ceilings, all 5 Pooled ceilings, peak RSS `<= 3072 MiB`, wall-clock `<= 580s`, and `torch.get_num_threads() == 1`.

---

## 3. Discrimination Control Matrix (Private `b-controls-r2/`)

All 5 independent wrong controls scored **`0.0`** decisively against the frozen hidden verifier:

| Control | Description | Reward | Cases Passed | Failed SLA Cells | Elapsed (s) | Peak RSS (MiB) | Pooled Transfer / Binding / TF / RE / Expr |
|---|---|---:|---:|---:|---:|---:|---|
| **`oracle`** | Role A reference submission (`solve.sh`) | **1.0** | **62/62** | **0/25** | 39.70 | 581.36 | 0.3681 / 0.3637 / 0.3387 / 0.3543 / 0.3405 |
| `nop` | Untouched starter workspace | **0.0** | 9/23 | all (exception) | 0.68 | 502.32 | N/A (`NotImplementedError`) |
| `standalone_bypass` | Compilable bypass ignoring upstream `Net`/prefix | **0.0** | 10/26 | all (F1/F2/F4/F5-F8) | 0.68 | 492.39 | N/A (failed F1 prefix/supplied/bypass & F2) |
| `decoupled_static` | Valid prefix & exact Shapley; single-release static solver ignoring switching/carryover/echo | **0.0** | 37/62 | **25/25** | 33.34 | 518.22 | 0.9839 / 1.0593 / 1.1141 / 1.0867 / 1.0019 |
| `strong_competent_baseline` | Full joint-history Bayesian HMM + exposure switches + binding drive + alternate retention + registration HMM + RE dropout masking + polarity persistence + 2-triplet cross-release echo + shared burst `q` + exact Shapley; omits only conditional channel correlation `rho` | **0.0** | 37/62 | **25/25** | 89.39 | 520.55 | 0.6974 / 0.7057 / 0.7101 / 0.7038 / 0.6841 |
| `r1_winner` | Archived Round 1 winning agent trajectory (`a-controls/r1_winner`) | **0.0** | 37/62 | **25/25** | 75.77 | 549.46 | 0.9606 / 0.9840 / 0.9800 / 0.9756 / 0.9452 |

---

## 4. Native Harbor 0.28.0 Double Baseline & Headroom Table

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, `62/62` passed, verifier elapsed **`44.763s`** (outer timeout `600.0s` = **`13.4x`** margin, well above `>= 4x`), peak RSS **`581.62 MiB`** (`<= 3072 MiB`), standalone Shapley max elementwise error `6.88e-14`.
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, `9/23` passed (`14` failed across all 8 families), verifier elapsed `0.674s`.

| Scope & Readout | Contract Limit | Harbor Oracle Loss | Oracle Headroom (%) | Strong Baseline Loss | R1 Winner Loss |
|---|---:|---:|---:|---:|---:|
| `regime_1_transfer` | 0.516 | 0.418624 | **18.87%** | 0.764344 | 0.969395 |
| `regime_1_binding` | 0.547 | 0.417144 | **23.74%** | 0.771779 | 0.984877 |
| `regime_1_tf` | 0.482 | 0.398507 | **17.32%** | 0.788896 | 0.986498 |
| `regime_1_re` | 0.500 | 0.400783 | **19.84%** | 0.775338 | 0.976867 |
| `regime_1_expression` | 0.500 | 0.387233 | **22.55%** | 0.753333 | 0.956909 |
| `regime_2_transfer` | 0.512 | 0.410920 | **19.74%** | 0.743625 | 0.968387 |
| `regime_2_binding` | 0.538 | 0.407210 | **24.31%** | 0.753278 | 0.992362 |
| `regime_2_tf` | 0.461 | 0.375115 | **18.63%** | 0.772640 | 0.992371 |
| `regime_2_re` | 0.505 | 0.413077 | **18.20%** | 0.773512 | 0.989136 |
| `regime_2_expression` | 0.498 | 0.394808 | **20.72%** | 0.749870 | 0.959346 |
| `regime_3_transfer` | 0.382 | 0.317560 | **16.87%** | 0.666753 | 0.947008 |
| `regime_3_binding` | 0.411 | 0.312708 | **23.92%** | 0.672481 | 0.973811 |
| `regime_3_tf` | 0.359 | 0.283748 | **20.96%** | 0.668235 | 0.955671 |
| `regime_3_re` | 0.353 | 0.294022 | **16.71%** | 0.653660 | 0.946951 |
| `regime_3_expression` | 0.366 | 0.283909 | **22.43%** | 0.642393 | 0.917794 |
| `regime_4_transfer` | 0.390 | 0.325103 | **16.64%** | 0.614851 | 0.957781 |
| `regime_4_binding` | 0.418 | 0.317542 | **24.03%** | 0.625192 | 0.984914 |
| `regime_4_tf` | 0.378 | 0.297618 | **21.27%** | 0.610706 | 0.985446 |
| `regime_4_re` | 0.389 | 0.309207 | **20.51%** | 0.612664 | 0.989490 |
| `regime_4_expression` | 0.393 | 0.295921 | **24.70%** | 0.590650 | 0.946674 |
| `pooled_transfer` | 0.440 | 0.368052 | **16.35%** | 0.697393 | 0.960643 |
| `pooled_binding` | 0.468 | 0.363651 | **22.30%** | 0.705682 | 0.983991 |
| `pooled_tf` | 0.410 | 0.338747 | **17.38%** | 0.710119 | 0.979996 |
| `pooled_re` | 0.427 | 0.354272 | **17.03%** | 0.703793 | 0.975611 |
| `pooled_expression` | 0.429 | 0.340468 | **20.64%** | 0.684062 | 0.945181 |

Every single one of the 25 continuous SLA cells has oracle headroom in **`[16.35%, 24.70%]`** (strictly `>= 15%`), while every wrong control — including both `strong_competent_baseline` and archived `r1_winner` — fails all `25/25` SLA cells by 40%–172%.
