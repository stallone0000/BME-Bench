# Role B Independent Verification Report — `bme-232-naturebiotec-inferring-gene-regula` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Design**: All hidden test families, adversarial regime generators, calibration runs, and our independent Bayes-optimal reference solver (`b-controls-r1/bayes_ref.py`) were designed and frozen solely from agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to reading `solution/` or running Harbor `oracle`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper titles, author names, venues, DOIs, URLs, personal usernames, hostnames, shared paths, or mirror URLs (the sole match in `environment/LICENSE` is the verbatim required MIT copyright notice).
- **Environment & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user (Harbor Codex compatible), and sets deterministic CPU thread limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Verified authentic integration with the upstream single-target multiome expression/transfer MLP (`Net`), EWC diagonal retention (`EWC`), TF–RE motif normalized graph Laplacian (`graph`), TF–RE cosine binding (`cosine_similarity_0`, `network`), and exact Shapley cis/trans edge attribution (`contributions`). No toy/Kaggle regression.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically self-consistent. During blind verification against Harbor `oracle`, one subtle misreading in our initial draft generator (applying TF dropout *after* generating RE instead of before conditional RE generation) was identified and corrected to match Sentences 1–4 of `CONTRACT.md` ("given the TF row x, RE component j is Gaussian... Independent dropout then replaces each component with exact zero... The TF distribution and dropout rate vary by panel and convey no information about transfers, registration or instrument state given calibration"), after which both our independent Bayes reference and Harbor `oracle` agreed to 4 decimal places across all 25 SLA metrics.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-232-naturebiotec-inferring-gene-regula/tests/`)
- **`test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), creates `/logs/verifier`, cleans temporary scratch directories via `trap cleanup EXIT`, sets `TORCH_NUM_THREADS=1` and CPU BLAS caps, invokes `/tests/verify_worker.py`, and guarantees valid fallback `results.json` and `reward.txt` (`0.0`) on any abnormal candidate crash/OOM/timeout.
- **`verify_worker.py`**: Self-contained, deterministic, offline verifier enforcing **44 mandatory hidden checks across 8 distinct adversarial families** (zero reliance on pre-computed workspace outputs, zero network access):
  1. **`F1_prefix_and_integrity` (5 checks)**: Exact SHA-256 verification of frozen prefixes of `/workspace/transfer.py` and `/workspace/edges.py` up to `# EDIT BELOW`; module import check; numerical fidelity of supplied `model` (`< 1e-12`), `network` binding (`< 1e-12`), and `penalty` (`< 1e-10`) including isolated motif nodes and `smooth = 0`; dynamic anti-bypass test verifying `edges.contributions` tracks distinct arbitrary `Net` parameterizations to `<= 2e-6`.
  2. **`F2_exact_shapley_and_boundaries` (5 checks)**: Independent exact Shapley checks across $d \in \{4,\dots,11\}$ covering all-zero, single-feature TF/RE, sparse, and dense profiles (`<= 2e-6` elementwise, `<= 2e-5` efficiency row sum, parameter/query immutability); domain-corner and boundary parameter checks (`(4,1,2)`, `(11,1,2)`, `(5,4,10)`, `(6,4,2)`, `burst ∈ {0,1}`, `retain ∈ {0,1}`, `keep ∈ {0,1}`, `smooth=0`, all-zero `motif`, deterministic zero-containing transitions, `shift=0`, all-zero TF/RE rows, `1` and `8` active `direction` rows, early-terminated streams, polytope bounds, and read-only input immutability).
  3. **`F3_causality_determinism_isolation` (3 checks)**: Exact reproducibility (`<= 1e-12`) across an intervening target stream; exact isolation (`<= 1e-12`) under interleaved dual streams; contract ignore rules (`bridge` ignored at epoch 0, `start` ignored at epoch >= 1 within `<= 1e-12`).
  4. **`F4_regime_1_carryover_burst_hmm` (6 checks, 896 streams × 6 releases)**: Heavy 2-stage carryover (`retain ∈ [0.62, 0.88]`), high burst damage (`0.18–0.26`), strongly correlated 3×3 error covariance (`ρ ∈ [0.68, 0.86]`), sticky 12-state registration/polarity HMM, plus 384 live in-stream Shapley + polytope audits.
  5. **`F5_regime_2_dropout_scrambling_motif` (6 checks, 896 streams × 6 releases)**: Severe RE dropout (`0.45–0.62`) with tight correlated TF→RE law (`R² ∈ [0.96, 0.992]`), unsticky scrambling transitions (`stay ∈ [0.08, 0.22]`), strong coherent motif-Laplacian prior (`smooth ∈ [5.0, 9.5]`), plus 384 live Shapley + polytope audits.
  6. **`F6_regime_3_polarity_hmm_anisotropic` (6 checks, 896 streams × 6 releases)**: Weak per-triplet TF→RE pairing (`R² ∈ [0.002, 0.015]`), anchored `start`, very sticky `bridge`/`move` with exact zeros (`stay ∈ [0.975, 0.996]`), high polarity persistence (`keep ∈ [0.985, 0.998]`), contrast-subspace polarity `shift`, RE-weighted `direction`, anisotropic correlated `cov` (`ρ ∈ [0.78, 0.91]`), heavy carryover, plus 384 live Shapley + polytope audits.
  7. **`F7_regime_4_multidim_nonlinear_precision` (6 checks, 896 streams × 6 releases)**: Full marginal domain spread (`d` up to 11, `k` up to 4; 4–8 active hidden rows) with coupled carryover, burst, correlated `cov`, sticky HMM, and motif prior, plus 384 live Shapley + polytope audits.
  8. **`F8_pooled_sla_and_resources` (7 checks)**: Pooled arithmetic mean across all 4 regimes on all 5 readouts, peak process RSS `<= 3072 MiB`, and wall-clock runtime `<= 580s`.

---

## 3. Native Harbor 0.28.0 Double Baseline & Headroom Table
- **Harbor `oracle`**: `reward.txt = 1.0`, **44/44 pass**, `0` Harbor exceptions, verifier elapsed **`42.40 s`** (total Harbor job `57 s`; `verifier.timeout_sec = 600 s` gives **`14.15×`** margin >= `4×`), peak RSS **`522.71 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, **6/44 pass (38/44 fail)**, `0` Harbor exceptions, verifier elapsed `0.03 s` (total Harbor job `14 s`).
- **Independent Bayes Reference (`independent_bayes_ref`)**: `reward.txt = 1.0`, **44/44 pass**, matches Harbor `oracle` to 4 decimal places on all 25 SLA metrics.

| Scope | Axis | `CONTRACT.md` Limit | Harbor `oracle` Loss | `independent_bayes_ref` Loss | Oracle Headroom |
|---|---|---:|---:|---:|---:|
| Regime 1 | Transfer | 0.568 | 0.4512 | 0.4512 | +20.56% |
| Regime 1 | Binding | 0.621 | 0.4877 | 0.4877 | +21.46% |
| Regime 1 | TF | 0.556 | 0.4425 | 0.4425 | +20.42% |
| Regime 1 | RE | 0.581 | 0.4501 | 0.4501 | +22.53% |
| Regime 1 | Expression | 0.515 | 0.4252 | 0.4252 | +17.44% |
| Regime 2 | Transfer | 0.431 | 0.3219 | 0.3219 | +25.32% |
| Regime 2 | Binding | 0.474 | 0.3180 | 0.3180 | +32.91% |
| Regime 2 | TF | 0.415 | 0.2681 | 0.2681 | +35.40% |
| Regime 2 | RE | 0.442 | 0.3009 | 0.3009 | +31.92% |
| Regime 2 | Expression | 0.371 | 0.3083 | 0.3084 | +16.89% |
| Regime 3 | Transfer | 0.497 | 0.3911 | 0.3911 | +21.31% |
| Regime 3 | Binding | 0.545 | 0.4404 | 0.4404 | +19.19% |
| Regime 3 | TF | 0.468 | 0.3767 | 0.3767 | +19.50% |
| Regime 3 | RE | 0.497 | 0.4174 | 0.4175 | +16.01% |
| Regime 3 | Expression | 0.445 | 0.3646 | 0.3646 | +18.06% |
| Regime 4 | Transfer | 0.353 | 0.2788 | 0.2788 | +21.01% |
| Regime 4 | Binding | 0.377 | 0.2887 | 0.2887 | +23.42% |
| Regime 4 | TF | 0.329 | 0.2597 | 0.2597 | +21.07% |
| Regime 4 | RE | 0.345 | 0.2744 | 0.2744 | +20.47% |
| Regime 4 | Expression | 0.315 | 0.2587 | 0.2587 | +17.89% |
| **Pooled** | **Transfer** | **0.454** | **0.3608** | **0.3607** | **+20.54%** |
| **Pooled** | **Binding** | **0.495** | **0.3837** | **0.3837** | **+22.48%** |
| **Pooled** | **TF** | **0.434** | **0.3367** | **0.3368** | **+22.41%** |
| **Pooled** | **RE** | **0.453** | **0.3607** | **0.3607** | **+20.37%** |
| **Pooled** | **Expression** | **0.404** | **0.3392** | **0.3392** | **+16.04%** |

Minimum headroom across all 25 continuous SLA axes: **`+16.01%`** (`>= 15%` everywhere); all 5 pooled axes sit cleanly in **`+16.04%` to `+22.48%`**.

---

## 4. Independent Wrong-Control Discrimination Matrix
All control scripts and JSON outputs are stored privately under `authoring/bme-232-naturebiotec-inferring-gene-regula/b-controls-r1/`. Every control was evaluated against the exact frozen `/tests/test.sh` inside a throttled `--rm --cpus=2` Docker container:

| Control | Category | Pass / Total | Failed Families | Reward |
|---|---|---:|---|---:|
| `independent_bayes_ref` | Independent exact Bayes posterior-mean reference | 44 / 44 | None | **1.0** |
| `control_1_nop` | Control 1: Untouched starter workspace | 6 / 44 | F1, F2, F3, F4, F5, F6, F7, F8 (38 fails) | **0.0** |
| `control_2_standalone_bypass` | Control 2: Compilable bypass ignoring upstream LINGER path | 10 / 44 | F1, F2, F4, F5, F6, F7, F8 (34 fails) | **0.0** |
| `control_3a_no_carryover` | Control 3a: Decoupled (ignores 2-stage carryover `retain`) | 19 / 44 | F4, F5, F6, F7, F8 (all 25/25 SLA cells) | **0.0** |
| `control_3b_no_burst` | Control 3b: Decoupled (ignores shared `burst` damage) | 19 / 44 | F4, F5, F6, F7, F8 (all 25/25 SLA cells) | **0.0** |
| `control_3c_diag_cov` | Control 3c: Decoupled (diagonal `cov` only) | 23 / 44 | F4, F5, F6, F7, F8 (21/25 SLA cells) | **0.0** |
| `control_3e_no_motif` | Control 3e: Decoupled (drops `motif` graph Laplacian prior) | 31 / 44 | F5, F6, F7, F8 (13/25 SLA cells) | **0.0** |
| `control_3f_no_hmm` | Control 3f: Decoupled (drops 12-state Markov HMM) | 43 / 44 | F6 (Regime 3) | **0.0** |
| `control_4a_strong_decoupled_plugin` | Control 4a: Strong competent baseline (exact 12-state HMM + PM + burst/cov/dropout/motif/carryover, decoupled $(z_0, z_1)$ plugin) | 23 / 44 | F4, F5, F6, F7, F8 (21/25 SLA cells across all 5 quantitative families) | **0.0** |
| `control_4b_strong_exact_map` | Control 4b: Strongest discrete baseline (100% exact joint $(z_0, z_1, \pi, S)$ HMM + exact Shapley, discrete MAP commitment) | 41 / 44 | F4 (Regime 1), F6 (Regime 3) — 2 distinct hidden families | **0.0** |
| `control_5_r0_winner` | Control 5: Archived Round 0 winning submission (`a-controls/r0_winner`) | 18 / 44 | F3, F4, F5, F6, F7, F8 (26 fails; fails all 25/25 SLA cells) | **0.0** |

All 10 wrong controls—including both strong competent baselines (`strong_decoupled_plugin` failing 5/5 quantitative families and `strong_exact_map` failing 2 distinct hidden families) and the archived Round 0 winner (`r0_winner` failing 26/44 checks including all 25/25 SLA cells)—score **`0.0`**.

---

## 5. Hygiene Verification
- Manual verification image `bmebench-b-bme-232-naturebiotec-inferring-gene-regula:verify` removed; zero orphaned containers remain.
- No control files or temporary artifacts exist inside `tasks/bme-232-naturebiotec-inferring-gene-regula/`.
- Ready for Role C evaluation (`status: ready_for_c`).
