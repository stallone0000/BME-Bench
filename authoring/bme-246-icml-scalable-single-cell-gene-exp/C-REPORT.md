# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

- **Task ID**: `bme-246-icml-scalable-single-cell-gene-exp`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (offline CPU execution: `cpus = 2`, `memory_mb = 4096`, `gpus = 0`)
- **Audit Round**: Round 2
- **Final Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (IRON LAW)

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json` (`pub_year: 2026`, ICML 2026, arXiv:2511.02986v2 dated 1 Jun 2026). |
| `paper.pdf` & `paper.txt` exist and valid | **PASS** | `authoring/.../paper.pdf` is a valid 42-page PDF (`pdfinfo` verified: *Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models*); `authoring/.../paper.txt` is **144,787 bytes** (`>= 14,000` chars required) matching the full paper text. |
| `PROVENANCE.md` concrete mapping | **PASS** | Maps §3.1, §3.2, §3.3, Appendix C, Appendix E.1, and §4 to concrete upstream files (`vae.py`, `models.py`, `layers.py`, `nnets.py`, `stochastic_layers.py`, `distributions.py`, `datamodule.py`, `evaluations.py`) and explicitly documents Round 1 and Round 2 synthetic benchmark extensions. |
| `upstream-repo/` exists with exact `head_sha` | **PASS** | Local `git rev-parse HEAD` returns `3be2f3a7f2ad11f262b8f58cc8eecea90b46e8e6`, matching `seed_spec.json` and `PROVENANCE.md` verbatim. |
| Substantive upstream code on critical execution path | **PASS** | Direct line-level comparison confirms verbatim upstream PyTorch modules in `environment/`: `nnets.py` (`Decoder`, 48/58 non-empty lines shared with `src/scldm/nnets.py`), `layers.py` (`MLP`, `CrossAttention`, `CrossAttentionBlock`, 96/107 lines shared with `src/scldm/layers.py`), and `counts.py` (`NegativeBinomialTransformerLayer`, `log_nb_positive`, derived from `stochastic_layers.py` and `distributions.py`). Runtime execution is enforced via PyTorch forward pre-hooks on all three modules plus module-swap sensitivity (`standalone_bypass == 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

| Check | Status | Verified Evidence |
|---|---|---|
| Zero paper title, authors, venue, DOI, arXiv/bioRxiv, GitHub/GitLab leaks | **PASS** | Full recursive case-insensitive grep across `tasks/bme-246-icml-scalable-single-cell-gene-exp/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 matches** for `scldm`, `czi-ai`, `2511.02986`, author names, `latent diffusion`, `scalable single-cell`, `icml`, `pmlr`, `arxiv`, `biorxiv`, `doi.org`, `github.com`, `gitlab.com`. |
| Zero local host/user/path/mirror leaks | **PASS** | Full recursive grep returned **0 matches** for local usernames, hostnames, internal groups, shared data paths, or domestic mirror URLs. |
| License notice compliance | **PASS** | Upstream MIT copyright notice retained cleanly only in `environment/LICENSE.md`. |
| `task.toml` metadata hygiene | **PASS** | `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]` section, `verifier.timeout_sec = 720.0`, `agent.timeout_sec = 3600.0`. |
| Workspace & task directory cleanliness | **PASS** | Only canonical task files present (`task.toml`, `instruction.md`, `environment/*`, `solution/*`, `tests/*`); `solution/solve.sh` and `tests/test.sh` both have executable permissions (`+x`); zero stray artifacts or private controls leaked into `tasks/`. |

---

## 3. Real-BME-Systems Authenticity Gate

| Check | Status | Verified Evidence |
|---|---|---|
| Authentic BME computation grounded in upstream repo | **PASS** | Genuine single-cell transcriptomics inverse measurement problem driven by the upstream cross-attention NB latent decoder (`Decoder` + `CrossAttentionBlock` + `NegativeBinomialTransformerLayer`): jointly infers per-cell lineage/response posteriors and extracellular ambient RNA fractions under gene capture efficiencies, 3 shared reagent lots, reciprocal switching capture buffers, cartridge wiring polarity, 2-cycle/2-lane packet address permutations with bursty bit flips, Poisson index tags, and 3 intersecting physical tissue/collection tracks. |
| Authorized base image & root user | **PASS** | `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and copies only `*.py *.md` into `/workspace/`. |
| Offline deterministic execution & memory budget | **PASS** | 100% offline, deterministic (`dw=0.0, df=0.0` across repeats and intervening fields), CPU-only (`cuda_initialized=False`, `torch_threads=2`, `os_threads=4`), peak RSS **`736.98 MiB`** (`<= 2048 MiB` contract limit and well under `3 GiB`). |

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

| Check | Status | Verified Evidence |
|---|---|---|
| Not self-fuzzable / no closed-form recipe leak | **PASS** | `environment/CONTRACT.md` specifies only the forward physical generative model, invariants, and scoring metrics/ceilings — zero leakage of inverse inference recipes (no mention of cavity belief propagation, spectral SVD/k-means separation, or forward-backward packet smoothing). |
| Solution integrity (`solution/solve.sh`, `solution/inverse.py`) | **PASS** | `solve.sh` cleanly patches `nnets.py` after `def reconstruct(` and copies `inverse.py`. `inverse.py` implements principled NumPy belief propagation + spectral lot/buffer estimation + packet registration HMM with zero `/tests/` access or cheating. |
| 100% fairness & oracle headroom | **PASS** | All 30 continuous ceilings (4 regimes × 6 metrics + 6 pooled) in `tests/run_verifier.py` match `environment/CONTRACT.md` verbatim. Oracle passes 61/61 checks with **`+15.24%` to `+35.37%`** headroom on every continuous ceiling (binding pooled headroom `+17.45%` on Boundary; tightest regime headroom `+15.24%` on Sparse Index Boundary) and **`13.0×`** runtime timeout headroom (`55.18s` vs `720.0s`). |
| Discrimination controls & Round 1 winner rejection | **PASS** | Verified directly in `authoring/.../b-controls/r2/summary.json` and `ctrl6_staged_strong_baseline/logs/results.json`: `nop` (`0.0`), `standalone_bypass` (`0.0`, 11/61), `decoupled_naive` (`0.0`, 31/61, fails 30/30 ceilings), `strong_competent_baseline` (`0.0`, 30/61, fails 30/30 ceilings), archived **`r1_winner`** (`0.0`, 31/61, fails all 30/30 ceilings across all 4 regimes, pooled lineage `0.3666` vs `0.02972`), and near-oracle **`staged_strong_baseline`** (`0.0`, 45/61, fails 16 ceilings across 4 hidden families: `sparse_index`, `clock_bursts`, `fragmented_tissue`, `pooled`). |

---

## 5. Role B Native Harbor 0.28.0 Receipts Verification

Verified directly on disk (timestamps confirm both runs executed at `2026-12-31 16:31–16:32 +0800`, **after** the latest task file modification at `16:31:11 +0800`):

- **Oracle receipt** (`synth/b-verify-jobs/bme-246-icml-scalable-single-cell-gene-exp-oracle/bme-246-icml-scalable-single-cel__L3ugnF6/`):
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `n_errors: 0`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: **61/61 passed, 0 failed**, 8 families executed (`F1` 10/10, `F2` 4/4, `F3` 10/10, `F4`–`F7` 7/7 each across 192 fields = 768 scored fields, `F8` 9/9), `elapsed_sec: 55.18`, `peak_rss_mib: 736.98`.
- **Nop receipt** (`synth/b-verify-jobs/bme-246-icml-scalable-single-cell-gene-exp-nop/bme-246-icml-scalable-single-cel__rYKQ9p6/`):
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `n_errors: 0`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: **7/15 passed, 8 failed** cleanly (`NotImplementedError`), `elapsed_sec: 0.02`, `peak_rss_mib: 512.78`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Forward Physics & Packet Addressing (`tests/generator.py`)**:
   - Verified `ids = pairs_np[c, 2*h:2*h+2, :].reshape(4)` maps `a = 2*t + d` to `pairs[c, 2h+t, d]` in C-order, matching `CONTRACT.md`.
   - Verified doubly-centered `log_m` (subtracting column means then row means preserves both axis-0 and axis-1 zero means algebraically), centered `g`, reciprocal buffer multiplier `exp((1 - 2*u[c,h]) * g)`, Gamma-Poisson NB variance `mu + mu^2 / theta`, XOR packet routing `counts[ids[a], j] = X[ids[a ^ s], j]`, and tag Poisson rates `λ × (0.84 if y == (bit XOR v) else 0.16)` with `v = u XOR w` and `k=0` (lane), `k=1` (cycle).
2. **Scoring Metrics & Populations (`tests/run_verifier.py`)**:
   - Verified `W.reshape(N, 5, 3)` marginals `pL` (`sum(axis=2)`) and `pR` (`sum(axis=1)`), half-Brier losses `A` and `R`, unnormalized full-panel unmeasured Hellinger-scaled loss `J = (500000 / |U|) * sum((sqrt(Q) - sqrt(P))^2)`, per-field ambient RMSE, boolean-deduplicated `discordant` (`v == 1 & s0 != s1`) and `boundary` (channel 0 lineage transitions ∪ channel 1 response transitions) populations, and equal field/regime averaging. All 30 ceilings match `CONTRACT.md` to the last digit.
3. **Hook Coverage, Lineage Exchangeability & Resource Assertions (`tests/run_verifier.py`)**:
   - Verified `IMMUTABLE_FILES` SHA-256 digests and `NNETS_PREFIX_LEN = 1825` / `NNETS_PREFIX_SHA256` match workspace files byte-for-byte.
   - Verified forward pre-hooks accumulate matched latent rows and queried genes across batched or looped calls (no unfair batching constraint), lineage permutations `[1,0,2,3,4]` and `[2,4,0,3,1]` map `w_exp = w_base[:, row_order]` cleanly (`err_w <= 1e-13` on oracle), and CPU thread check (`torch_threads <= 2 and os_threads <= 8`) is non-flaky.

---

## 7. Final Decision

All mandatory authenticity, grounding, anonymity, fairness, Harbor 0.28.0 receipt, and adversarial discrimination checks pass with **0 real defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
