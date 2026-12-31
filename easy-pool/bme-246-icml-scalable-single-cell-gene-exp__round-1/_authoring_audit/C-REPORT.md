# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

- **Task ID**: `bme-246-icml-scalable-single-cell-gene-exp`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline inference; `cpus = 2`, `memory_mb = 4096`, `gpus = 0`)
- **Round**: Round 1 (post-R0 hardening after `gpt-6.2-sol medium` solved R0)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`98 / 100`** (0 real defects)

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication Year | `seed_spec.json` (`pub_year: 2026`, ICML 2026, PMLR 306, arXiv:2511.02986v2) | PASS |
| `paper.pdf` | Exists via symlink (`prefetched/.../paper.pdf`), valid PDF 1.7, 42 pages, 10,003,032 bytes | PASS |
| `paper.txt` | Exists via symlink (`prefetched/.../paper.txt`), `144,787` chars (`>= 14,000` required) | PASS |
| `PROVENANCE.md` | Maps concrete Paper Sections/Equations (§3.1 (1), §3.2 (2–5), §3.3, App. C, App. E.1 (13–16), §4/App. I.8/K.3) to upstream `src/scldm/*` files and documents Round 1 extensions | PASS |
| `upstream-repo/` | Exists locally; `git rev-parse HEAD` == `3be2f3a7f2ad11f262b8f58cc8eecea90b46e8e6`, matching `seed_spec.json` `head_sha` | PASS |
| Critical-Path Upstream Integration | Verbatim code reuse from `src/scldm/`: `environment/layers.py` (`MLP`, `CrossAttention`, `CrossAttentionBlock`: 116/129 lines match upstream), `environment/nnets.py` (`Decoder`: 52/65 lines match upstream), `environment/counts.py` (`NegativeBinomialTransformerLayer` + `log_nb_positive`: 48 & 46 lines match upstream `stochastic_layers.py` & `distributions.py`). Enforced at runtime by forward pre-hooks on `Decoder`, `Decoder.decoder_cross_attention`, and `NegativeBinomialTransformerLayer` across all 15 latent exemplars and all 96 gene IDs; `ctrl2_standalone_bypass` verified `0.0` (`23/83`). | PASS |

---

## 2. Day-1 Anonymity & Local Infrastructure Hygiene Audit (PASS)

- **Regex scan across all files in `tasks/bme-246-icml-scalable-single-cell-gene-exp/`**:
  - **0 matches** for paper title, author surnames, venue (`ICML`, `PMLR`), DOI, arXiv/bioRxiv IDs (`2511.02986`), GitHub/GitLab URLs, or upstream repo/package identifiers (`scldm`, `czi-ai`).
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`environment/LICENSE.md`**: Retains only the standard MIT copyright notice (`Copyright (c) 2025 Chan Zuckerberg Initiative`) required for redistributing upstream MIT code, with zero paper/author/venue/URL leakage.
- **`task.toml`**: Verified `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]` section, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`.
- **Public SHA-256 manifest**: All 10 files in `tasks/bme-246-icml-scalable-single-cell-gene-exp/` match `PUBLIC-HANDOFF.md` byte-for-byte; `nnets.py` prefix length (`1825` bytes) and SHA-256 (`cb648ca2289a7f...`) match `tests/verify.py`.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Biomedical Engineering Mechanism**: Authentic computational single-cell transcriptomics inverse measurement problem directly extending the upstream PyTorch single-cell neural expression decoder (`Decoder` + `CrossAttentionBlock` + `NegativeBinomialTransformerLayer`):
  - Two-lane split-panel readout (`band in {0, 1}`, 48 genes per band) with hidden time-varying binary band orientations `s[c,t,b]` and sparse Poisson index tags (`0.84*lambda` / `0.16*lambda`).
  - Unknown 3-lot cartridge reagent multipliers (`m[z[c], j]`, double-centered in log space) coupled with spike-calibrated per-gene field capture efficiency `e[j]`.
  - Pre-capture extracellular ambient RNA load (`f_i`) mimicking active cellular programs, three crossing 1D spatial/collection tracks (`paths[0..2]`), and unmeasured gene proportion reconstruction (`Q = weights @ P`).
- **Container & Resource Contract**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and copies only `*.py *.md`.
  - 100% offline deterministic CPU execution (`gpus = 0`, no CUDA initialization, `torch.get_num_threads() <= 2`).
  - Oracle peak RSS: `819.1 MiB` (`<= 3072 MiB` budget, `3.75x` headroom).
  - Oracle verifier runtime: `26.61s` (`<= 600s` timeout, `22.5x` headroom).

---

## 4. Anti-Shortcut, Fairness & Adversarial Control Audit (PASS)

- **No Shortcut / No Recipe Leak**: `environment/CONTRACT.md` specifies the data format, probabilistic forward measurement model, invariance requirements, and scoring ceilings cleanly without leaking any closed-form solver recipe. The coupled inverse problem (lane registration + 3-lot clustering + capture efficiency + ambient separation + 3 crossing spatial tracks) is non-convex and not self-fuzzable.
- **Oracle Integrity (`solution/solve.sh` + `solution/inverse.py`)**: Cleanly implements `Decoder.reconstruct` via `panel.profiles` + variational message passing across the 3 tracks, exact paired-lane registration factor, and cartridge log-spectrum clustering. Zero `/tests/` access, zero runtime patching, zero external state.
- **Adversarial Controls Verified (`authoring/.../b-controls/logs/*`)**:
  - `ctrl1_nop`: `0.0` (`9/21` passed)
  - `ctrl2_standalone_bypass`: `0.0` (`23/83` passed; caught by hooks, lineage exchangeability, and 42/42 SLAs)
  - `ctrl3_decoupled_naive`: `0.0` (`41/83` passed; fails 42/42 SLAs)
  - `ctrl4_strong_competent_baseline`: Audited source (`b-controls/ctrl4_strong_competent_baseline/nnets.py`, 170 LOC): genuine bug-free baseline using `panel.profiles`, spike shrinkage, per-band tag-EM HMM, exact NB likelihood over 15-point `f` grid, and 3-track HMM BP with EM transitions; fails **`0.0`** (`46/83` passed, failing all 6 regimes + Pooled across 37/42 SLAs).
  - `ctrl5_strong_joint_no_lot`: Ultra-strong ablation with full 4-state joint orientation coupling and 3-track BP omitting only 3-lot clustering; fails **`0.0`** (`78/83` passed, failing `Lot contrast` on 5/6 metrics).
  - `ctrl6_r0_winner`: Archived Round 0 `gpt-6.2-sol medium` winning solution (`reward=1.0` in R0); fails **`0.0`** on Round 1 (`41/83` passed, failing all 6 regimes + Pooled across 42/42 SLAs by `-42.7%` to `-929.1%`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run)

Receipts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-246-icml-scalable-single-cell-gene-exp-{oracle,nop}` were verified directly and confirmed to postdate all task files (`verify.py` mtime `15:33:31`, oracle receipt `15:34:05`, nop receipt `15:34:36`):

- **Oracle (`bme-246-icml-scalable-single-cel__g9G2GMn`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: **`83/83` passed** across all 11 families (432 private scored fields + 16 probes), `elapsed_sec: 26.61`, `peak_rss_mib: 819.1`
  - **Fair Oracle Headroom**: Minimum headroom across all 42 continuous SLAs is **`+17.72%`** (`Depth and prevalence skew / resting`: `0.02995 <= 0.0364`), strictly satisfying `>= 15%` headroom on every metric.
- **Nop (`bme-246-icml-scalable-single-cel__UkyJZtE`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: **`9/21` passed** (`10/11` families failed cleanly).

---

## 6. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`)

1. **Scoring Metrics (`score_field`)**: Verified exact algebraic equivalence for lineage/response Brier losses (`A`, `R`), unmeasured-gene Hellinger-squared reconstruction error (`J = (500000 / |U|) * sum((sqrt(Q) - sqrt(P))^2)` using full-panel proportions without normalizing on `U`), per-field ambient RMSE, `Split` mask (`pairs[s[:,:,0] != s[:,:,1]]`), and `Boundary` union mask across non-wrapping channel-0 lineage edges and channel-1 response edges (each cell counted once).
2. **Forward Measurement Model (`make_synthetic_field`)**: Verified Gamma-Poisson NB variance `mu + mu^2 / theta`, double-centered `log_m` over `(3, G)`, Poisson spikes (`exposure * e`), exact band-wise lane swap `X[i(a XOR s[c,t,b]), j]`, and independent Poisson tags (`0.84*lambda` / `0.16*lambda`).
3. **Ceilings & Invariants**: Programmatic cross-check confirmed **0 mismatches** across all 42 ceiling values between `CONTRACT.md` and `tests/verify.py`. Lineage block-swap (`err_w=6.22e-15`, `err_f=1.67e-15`, `unswapped_max_diff=1.0000`) and full 5-lineage permutation (`err_w=5.22e-15`, `err_f=2.16e-15`, `unperm_max_diff=1.0000`) directly enforce the contract's lineage exchangeability invariant; all 10 boundary/stability probes (`L=2`, `|U|=1`, `|U|=64`, partial/all-zero spikes, zero ambient, all-zero cells, `N=12288, L=128`, RSS `<= 3072 MiB`) match `CONTRACT.md` verbatim.

---

## Decision

Zero real defects found across provenance, anonymity, authenticity, fairness, adversarial controls, ground-truth alignment, and native Harbor 0.28.0 receipts. Approved as **`ready_for_luna`** with score **`98`**.
