# BME-Bench Role C Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-246-icml-scalable-single-cell-gene-exp`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only offline execution; `gpus = 0`)
- **Verdict**: `ready_for_luna`
- **Score**: `96 / 100`
- **Real Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Verification (PASS)

| Check | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | **PASS** | `seed_spec.json` records `pub_year: 2026` (ICML 2026, arXiv:2511.02986v2, 1 Jun 2026). |
| `paper.pdf` exists & valid PDF | **PASS** | `authoring/.../paper.pdf` resolves to a valid PDF 1.7 document, 42 pages, `10,003,032` bytes. |
| `paper.txt` exists & `>= 14,000` chars | **PASS** | `authoring/.../paper.txt` has `144,787` bytes (`4,797` lines) of full paper text. |
| `PROVENANCE.md` crosswalk | **PASS** | Maps concrete paper sections/equations (§3.1 (1), §3.2 (2–5), §3.3 stage 1, App. C properties 3–4, App. E.1 (13–16), §4 Table 1, App. I.8/K.3) to exact upstream `src/scldm/` modules (`vae.py`, `layers.py`, `nnets.py`, `stochastic_layers.py`, `distributions.py`, `models.py`, `datamodule.py`, `evaluations.py`). |
| `upstream-repo/` & exact `head_sha` | **PASS** | `git rev-parse HEAD` confirms exact `3be2f3a7f2ad11f262b8f58cc8eecea90b46e8e6`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive source-code integration on critical path | **PASS** | Verbatim upstream line overlap: `environment/counts.py` 56/56 (`100.0%`, from `distributions.py` & `stochastic_layers.py`), `environment/layers.py` 72/82 (`87.8%`, from `layers.py` with CPU SDPA), `environment/nnets.py` 40/50 (`80.0%`, from `nnets.py`). Critical execution path `panel.profiles -> Decoder.forward -> CrossAttentionBlock -> NegativeBinomialTransformerLayer.forward` is verified active and causally necessary (`02_standalone_bypass` scores `0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Paper/Repo Leak Scan (`tasks/bme-246-icml-scalable-single-cell-gene-exp/**`)**: Case-insensitive regex scan across all task files (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0 matches** for paper title phrases, author surnames (`Palla`, `Babu`, `Dibaeinia`, `Pearce`, `Donghui`, `Karaletsos`, `Tomczak`), venue (`ICML`, `PMLR`, `Seoul`), DOI, arXiv/bioRxiv IDs (`2511.02986`), repo identifiers (`scldm`, `czi-ai`), or `http(s)://` / GitHub / GitLab URLs.
- **MIT License Notice**: `environment/LICENSE.md` retains only the legally required institutional MIT copyright line (`Copyright (c) 2025 Chan Zuckerberg Initiative`) with no paper title, authors, venue, project name, or URL.
- **Local Infrastructure / Mirror Leak Scan**: **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Immutable File Integrity**: All 8 files in `environment/` match `PUBLIC-HANDOFF.md` SHA-256 digests and `tests/run_verifier.py` (`FROZEN_SHA256` and `NNETS_PREFIX_LEN = 1825`, `NNETS_PREFIX_SHA256 = cb648ca2289a7fe2dffe82f7ff196639bfc74a56269346e53a9ca752d5d675d8`) bit-for-bit.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Gate (PASS)

- **Authorized Base Image & Root User**: `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, retains default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and copies only `*.py *.md` into `/workspace/`. No network calls or external checkpoints.
- **Authentic Computational Systems Biology Problem**: Partial-panel single-cell spatial transcriptomics inverse inference directly coupled to the frozen upstream gene-query cross-attention `Decoder` and `NegativeBinomialTransformerLayer` count head. Solvers must perform coupled inference across 3 intersecting spatial/collection channel topologies (lineage tracks, response tracks, ambient load runs), jointly estimate unknown multiplicative per-gene capture efficiencies from noisy Poisson spike-ins and overdispersed NB counts, separate extracellular RNA mimicking genuine cellular programs from true transcriptional activation, and preserve sharp boundaries for unmeasured-gene Hellinger reconstruction.
- **Offline Determinism & Resource Envelope**: Oracle runs 100% offline on CPU (`gpu_used = False`), `max_diff = 0.00e+00` across repeated calls and gene-column permutations, peak RSS `671.88 MiB` (`<= 3072 MiB` / 3 GiB), and verifier runtime `12.017s` (49.9× margin under the `600s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Non-Trivial / Non-Fuzzable**: Non-convex coupled graphical-model + nuisance-parameter inverse inference evaluated on 108 hidden fields across 12 regimes (`N <= 12288`, `2 <= L <= 128`). `CONTRACT.md` specifies the generative measurement model, invariance tolerance (`1e-6`), and scoring formulas/ceilings cleanly without leaking closed-form solver recipes.
- **Solution Integrity**: `solution/solve.sh` only replaces `Decoder.reconstruct` in `/workspace/nnets.py` (preserving the exact 1,825-byte frozen prefix) and copies `solution/inverse.py`. Zero `/tests/` access, zero hardcoded seeds/labels, genuine execution through `panel.profiles` and `counts.log_nb_positive`.
- **Verified Wrong-Control Matrix (`authoring/.../b-controls/logs/`)**:
  - `01_nop`: **0.0** (`2/32` pass)
  - `02_standalone_bypass`: **0.0** (`12/32` pass; fails `F1/forward_execution_and_immutability`, `F1/causal_latent_swap_antibypass`, all 12 regimes, and all 6 pooled SLAs)
  - `03_decoupled_static`: **0.0** (`14/32` pass; fails all 12 regimes and all 6 pooled SLAs)
  - `04_strong_competent_v2` (EB spike + exact 1D HMM Ch2 + Baum-Welch EM 1D HMMs Ch0/Ch1): **0.0** (`19/32` pass; fails 7 hidden regimes across `F4/F5/F6` and all 6 pooled SLAs)
  - `05_strong_competent_v3` (joint NB+spike MoM + exact 1D HMMs with fixed stickiness 0.90): **0.0** (`30/32` pass; fails `F6/R05_severe_bias_low_exp` and `F7/pooled_resting`)
  - `06_blind_ref_coupled` (Role B's independent blind solver written purely from `CONTRACT.md`): **1.0** (`32/32` pass; pooled headroom `+20.1%` to `+40.2%`, `R07` lineage headroom `+18.5%`)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-246-icml-scalable-single-cell-gene-exp-oracle/bme-246-icml-scalable-single-cel__vk4a5aK`):
  - `verifier/reward.txt` == `1.0`, `result.json` has `reward_valid: true`, `exception_info: null`, `task_checksum: 4082b442cdf8798db6cc11faacf00221e9f33c8b031ef5be1b12b651d581d4c0`.
  - `verifier/results.json`: `32/32` passed across all 7 families (`F1`–`F7`), `elapsed_sec = 12.017`, `peak_rss_mib = 671.88`.
  - Pooled oracle headroom across all 6 metrics: Lineage `+35.64%`, Active `+41.79%`, Resting `+20.85%`, Ambient `+25.48%`, Reconstruction `+38.66%`, Boundary `+21.89%` (all comfortably `>= 15%`).
  - Per-regime worst headroom: 71/72 checks `>= 15.0%`; single tightest out-of-distribution stress check (`R07_rapid_islands` lineage) is `0.026677` vs `0.0308` (`+13.39%` for oracle; `+18.5%` for blind ref) — acceptable minor note, not a defect.
- **NOP** (`bme-246-icml-scalable-single-cell-gene-exp-nop/bme-246-icml-scalable-single-cel__B79EuN9`):
  - `verifier/reward.txt` == `0.0`, `result.json` has `reward_valid: true`, `exception_info: null`, matching `task_checksum`.
  - `verifier/results.json`: `2/32` passed (`30` failed, failing cleanly at `F1/forward_execution_and_immutability` on `NotImplementedError`).
- **Post-Run Immutability**: All task files have timestamps `<= 2026-12-30 23:04:36 +08:00`, predating the Harbor oracle (`23:09:39–23:10:13 +08:00`) and nop (`23:10:22–23:10:39 +08:00`) executions.

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md` (PASS)

1. **Unmeasured-Gene Hellinger Loss `J` & Boundary Union (`tests/verifier_workloads.py` L414–438 vs `CONTRACT.md` L51–54)**:
   - Verifier computes `Q = weights @ P` (full 96 genes, no renormalization on unmeasured subset), `H = 0.5 * sum_{unmeasured} (sqrt(Q) - sqrt(P_true))^2`, `J = 1e6 * H / n_unmeas`, and constructs boolean union `bnd` over endpoints of adjacent channel-0 lineage transitions and channel-1 response transitions (counted once per cell). Exact 1:1 match with `CONTRACT.md`.
2. **Ambient Field-Level RMSE & Exact Ceilings (`tests/verifier_workloads.py` L7–23, L444 & `tests/run_verifier.py` L495–534 vs `CONTRACT.md` L54–65)**:
   - Verifier computes `sqrt(mean((fraction - true_f)^2))` per field *before* averaging across the 9 fields per regime (`3 PANEL_SEEDS × 3 bio samples`) and across the 12 regimes for pooled scores. All 6 pooled ceilings (`0.0218, 0.0235, 0.0194, 0.0935, 35.1, 88.4`) and all 6 per-regime ceilings (`0.0308, 0.0311, 0.0295, 0.112, 51.8, 106.0`) match `CONTRACT.md` verbatim with inclusive `<=` pass semantics.
3. **Boundary/Scale Edge Cases & Causal Latent Swap (`tests/run_verifier.py` L253–284, L367–431 vs `CONTRACT.md` L22–47)**:
   - Edge cases (`L=2`, `1` unmeasured gene, `64` unmeasured genes, all-zero count/ambient/spike entries, and `N=12288, L=128`) all stay strictly within `CONTRACT.md` valid input domains (`N <= 12288, 2 <= L <= 128`, nonnegative counts/ambient/spike, at least 1 measured and 1 unmeasured gene).
   - `causal_latent_swap_antibypass` swaps anonymous lineage `0` (`rows 0:3`) and lineage `1` (`rows 3:6`) in `latent` (leaving resting/active response structure intact) and checks `diff_unswapped >= 0.15` and `diff_swapped <= 1e-3`, cleanly proving causal reliance on the supplied frozen decoder without penalizing valid solvers (oracle achieves `5.88e-15`).

---

## 7. Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, baseline-discrimination, and native Harbor 0.28.0 receipt checks pass with **0 real defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
