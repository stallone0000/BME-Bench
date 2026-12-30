# Role C · Round 2 Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-232-naturebiotec-inferring-gene-regula`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, CPU-only deterministic offline execution)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Check | Evidence & Result | Status |
|---|---|---|
| Publication Year | `seed_spec.json`: `pub_year = 2025`, Nature Biotechnology (`DOI: 10.1038/s41587-024-02182-7`) | PASS |
| Full-Text `paper.txt` | Exists on disk (`91,482` bytes `>= 14,000` chars) | PASS |
| Valid `paper.pdf` | Exists on disk (`PDF document, version 1.7, 24 page(s)`, header `%PDF-1.7`) | PASS |
| `PROVENANCE.md` Mapping | Maps Paper Methods/Results lines to `code/lingergrn-1.106/LingerGRN/LINGER_tr.py` (`Net`, `EWC`, `graph`) and `LL_net.py` (`cosine_similarity_0`, `get_TF_RE`, `cis_shap`/`trans_shap`), and clearly distinguishes upstream code from synthetic R0/R1/R2 extensions | PASS |
| `upstream-repo/` Exact SHA | `git rev-parse HEAD` verified exact `17dd9c17d0f18dd613f96549fdaee8b8fcd07a9b` matching `seed_spec.json` | PASS |
| Critical-Path Integration | Verified line-by-line against `LINGER_tr.py` and `LL_net.py`: `Net`, `EWC`, normalized bipartite TF–RE `graph` Laplacian, `cosine_similarity_0`, and `network` binding/edge reduction are preserved verbatim in the locked prefixes of `environment/transfer.py` and `environment/edges.py`. Enforced by SHA-256 prefix locks, numerical checks (`<1e-12` / `<1e-10`), and dynamic anti-bypass sensitivity checks (`standalone_bypass = 0.0`). | PASS |

---

## 2. Day-1 Anonymity, Hygiene & Provenance Leak Audit

- **Regex scan across `tasks/bme-232-naturebiotec-inferring-gene-regula/`** (paper title, authors, venue, DOI, ResearchSquare/arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames `zhousongtang`/`shiqilong`/`hongyisen`/`stallone`, hostname `spark-7873`, group `labdata`, `/data/shared`, domestic mirror URLs):
  - **Only hit**: `environment/LICENSE:3:Copyright (c) [2023] [LINGER]` — the verbatim required MIT copyright notice with project-only copyright holder.
  - **Zero leaks** across `instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/transfer.py`, `environment/edges.py`, `environment/smoke.py`, `solution/**`, and `tests/**`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]`.
- **`PUBLIC-HANDOFF.md` SHA-256 integrity**: All 8 public file hashes verified identical on disk.

---

## 3. Real-BME-Systems Authenticity & Environment Audit

- **`environment/Dockerfile`**: Uses authorized base image `FROM bmebench-base-compbio-gpu:arm64`, preserves default `root` user, sets `PYTHONDONTWRITEBYTECODE=1` and thread caps (`2`), requires no compose override, runs 100% offline deterministically.
- **Resource & Runtime Budget**: Peak RSS `581.62 MiB` (`<= 3072 MiB` limit), verifier runtime `44.763s` (`13.4x` faster than the `600s` outer timeout and `580s` worker cap), `torch.get_num_threads() == 1` enforced.
- **BME Authenticity**: Substantively builds on single-target single-cell multiome GRN inference (`Net` MLP on 1 Mb TF + RE panels, Fisher-weighted EWC first-layer displacement penalty, normalized bipartite TF–RE motif Laplacian, cosine TF–RE binding matrix, and exact Shapley cis/trans edge attributions) coupled with a causal sequential inverse problem spanning 6 alternating releases, binding-driven exposure transitions, two-stage chamber transport conservation, scrambled triplet registration HMM with RE dropout, coupled polarity Markov chain, two-triplet delayed cross-correlated upstream echo, and shared burst damage. Not an offline JSONL puzzle or black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Contract Fairness & Anti-Leakage**: Every shape, domain (`4 <= d <= 11`, `1 <= k <= 4`, `2 <= n <= 10`), observation equation, unused-field rule, tolerance (`1e-12`, `1e-10`, `2e-6`, `2e-5`, `1e-8`), readout definition, stabilizer vector `(1, 0.05, 0.16, 0.16, 0.5)`, and all 25 SLA limits are completely and unambiguously stated in `instruction.md` and `environment/CONTRACT.md`, without leaking closed-form solver recipes.
- **Oracle Headroom**: Across all 25 continuous SLA cells (4 regimes × 5 readouts + Pooled × 5 readouts), Harbor oracle headroom spans **`16.35%` to `24.70%`** (every cell strictly `>= 15%`), with zero flaky host-load microbenchmarks.
- **Solution Cleanliness**: `solution/solve.sh` patches only below `# EDIT BELOW` in `transfer.py` and `edges.py`. `solution/fit.py` and `solution/explain.py` perform clean deterministic causal Bayesian filtering and exact subset-difference Shapley attribution with zero `/tests/` access, file I/O, or cheating.
- **Role B Discrimination Matrix (`b-controls-r2/results/`)** verified directly on disk:
  - `oracle`: `reward = 1.0`, `62/62` passed (`39.701s`, `581.36 MiB`).
  - `nop`: `reward = 0.0`, `9/23` passed.
  - `standalone_bypass`: `reward = 0.0`, `10/26` passed (fails prefix lock, supplied checks, anti-bypass, Shapley).
  - `decoupled_static`: `reward = 0.0`, `37/62` passed (fails `25/25` SLA cells; pooled losses `0.98–1.11`).
  - `strong_competent_baseline` (full joint-history Bayesian HMM with exposure switches, binding drive, alternate retention, registration HMM, RE dropout masking, polarity persistence, 2-triplet cross-release echo, shared burst `q`, and exact Shapley; omits only cross-channel noise correlation `rho`): `reward = 0.0`, `37/62` passed (fails `25/25` SLA cells across all 4 regimes; pooled losses `0.684–0.710`).
  - `r1_winner` (archived Round 1 winning trajectory from `HARBOR-SOL62M-R1.json`): `reward = 0.0`, `37/62` passed (fails `25/25` SLA cells across all 4 regimes; pooled losses `0.945–0.984`).

---

## 5. Native Harbor 0.28.0 Receipts Verification

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Timestamp ordering**: Latest task/test file edit was `2026-12-30 22:58:58`; Harbor oracle finished `23:04:27` and Harbor nop finished `23:04:45`, confirming Harbor evaluated the exact final task and verifier artifacts.
- **Oracle (`bme-232-naturebiotec-inferring-gene-regula-oracle`)**:
  - `verifier/reward.txt = 1.0`
  - `result.json`: `n_completed_trials = 1`, `n_errored_trials = 0`, `trial.exception_info = null`
  - `verifier/results.json`: `62/62` passed across all 8 hidden families (`F1`–`F8`), `shapley_standalone_max_elem_err = 6.88e-14`, `elapsed_sec = 44.763`, `peak_rss_mib = 581.62`, `torch_num_threads = 1`.
- **Nop (`bme-232-naturebiotec-inferring-gene-regula-nop`)**:
  - `verifier/reward.txt = 0.0`
  - `result.json`: `n_completed_trials = 1`, `n_errored_trials = 0`, `trial.exception_info = null`
  - `verifier/results.json`: `9/23` passed (`14` failed across all 8 families), `elapsed_sec = 0.674`, `peak_rss_mib = 502.34`.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/verifier.py` vs `CONTRACT.md`)

1. **Triplet Registration Mapping**: `verifier.py` (`re_rec[g, perm[s_idx]] = re_paired[g, s_idx]`) matches `CONTRACT.md` ("RNA-slot to recorded RE-slot maps ... For example `(120)` pairs RNA slot 0 to RE slot 1") and aligns with `solution/fit.py` (`re[g, PERM]`, `PAIRING = PERM + 3*np.arange(3)`).
2. **Delayed Cross-Correlated Echo & Shared Burst**: `verifier.py` draws `q_mult in {1, 16}` with prob `burst`, independent `U, V ~ N(0, q_mult * cov[g])`, sets `y[g] = mu_y + U`, `A_g = mu_A + scale[g] * (rho[g]*U + sqrt(1-rho[g]^2)*V)`, and `echo[g] = A_history[global_j - 2]` (`0` for `global_j < 2`) across release boundaries. Exact match to `CONTRACT.md`.
3. **Binding-Driven Exposure Transition & Two-Stage Conservation**: `verifier.py` evaluates `B(Z[epoch-2])` with exact `cosine_similarity_0` stabilizer `mean(norm)/1e6`, computes `logits = bias[m[epoch-1]] + einsum("jab,ab->j", drive, B)`, updates `H = a*H + (1-a)*u_e` then `O = b*O + (1-b)*H` using updated `H`, and verifies unused-field invariance (`<= 1e-12`) at epochs 0, 1, and `>= 2`. Exact match to `CONTRACT.md`.
4. **Scoring & SLA Ceilings**: Verified all 5 readout definitions, stabilizers `(1.0, 0.05, 0.16, 0.16, 0.5)`, `(epoch+1)` weighting, arithmetic mean pooling, and all `25/25` numeric limits in `verifier.py` against `CONTRACT.md` — 100% identical.

---

## Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, Harbor receipt, and Round 2 discrimination gates pass cleanly with **0 defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
