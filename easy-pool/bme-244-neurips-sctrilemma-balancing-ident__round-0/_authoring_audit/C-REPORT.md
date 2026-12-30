# BME-Bench v1.0 Role C Independent Engineering, Real-Systems & Anonymity Audit

**Task ID:** `bme-244-neurips-sctrilemma-balancing-ident`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu` (CPU offline execution, `cpus=2`, `memory_mb=4096`, `gpus=0`)  
**Decision:** **`ready_for_luna`**  
**Audit Score:** **96 / 100**  
**Defects:** `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Evidence | Result |
|---|---|---|
| Publication year (`2025`–`2026`) | `seed_spec.json`: `pub_year = 2026`, NeurIPS 2026 (`arXiv:2609.38840v3`) | **PASS** |
| `paper.pdf` valid PDF | `paper.pdf` (symlink to prefetched PDF, 1.8 MiB, `%PDF-1.7`, 44 pages) | **PASS** |
| `paper.txt` (`>= 14,000` chars) | `paper.txt` exists on disk: **156,082 chars** (157,357 bytes) | **PASS** |
| `PROVENANCE.md` mapping | Maps concrete Paper Sections/Equations/Algorithms (§§3.1–3.2, §4.1–4.3, §§5.1–5.3, Eqs 1–5, Alg 1, Fig 2/4) to exact upstream repo modules (`src/sctrilemma/model/{vae,modules,loss}.py`, `inference.py`, `experiments/fig4_interventions/run_interventions.py`, etc.) | **PASS** |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `cf906e7ee3b721e850d87ef2bec154324b526993`, matches `seed_spec.json` and `PROVENANCE.md` | **PASS** |
| Substantive source integration on critical path | `environment/panel/{vae,modules,loss}.py` directly integrate upstream `src/sctrilemma/model/{vae,modules,loss}.py` (only 72 diff lines on `vae.py` and 11 on `modules.py` for anonymization and adding the `intervene` hook). Both the agent intervention and the verifier's isolated readout execute the frozen `PanelVAE` (`GeneEmbeddingNetwork`, multiplicative `expr_mod`, 2 SwiGLU cross-attention encoder blocks, `z_modulated` decoder query gate, softmax + ZINB heads). Role B's `c2_standalone_bypass` failed (`0.0`). | **PASS** |

---

## 2. Day-1 Anonymity, Hygiene & `task.toml` Compliance (PASS)

- **Zero Provenance / Identity / Mirror Leaks:** Recursive case-insensitive grep across all 14 files in `tasks/bme-244-neurips-sctrilemma-balancing-ident/` (`instruction.md`, `task.toml`, `environment/**`, `solution/solve.sh`, `tests/**`) found **zero matches** for paper title (`scTrilemma`/`trilemma`), all 12 author names, venue (`NeurIPS`), `arXiv`/`2609.38840`, `bioRxiv`, `DOI`, `GitHub`/`GitLab` URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **Binary Archive Hygiene:** Both `environment/panel/panel.npz` and `environment/panel/weights.npz` contain clean tensor keys only, with all ZIP entry timestamps normalized to `(1980, 1, 1, 0, 0, 0)`.
- **`task.toml` Verification:**
  - `author_name = "BME-Bench"` (exact match).
  - No `[verifier.environment]` section.
  - Resources cleanly pinned (`cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, verifier timeout `600.0 s`, agent timeout `3600.0 s`).

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation:** The task instantiates the real single-cell RNA-seq representation/reconstruction trilemma on a 72-gene targeted assay across 8 donors × 2 conditions × 2 sublibraries (`B=32` blocks, `N=1152` cells/cohort). Agents must jointly infer clean cellular expression fractions `P` under coupled technical distortions (block-by-gene capture efficiency with partial probe failures, cell-level exposure along a partially bio-aligned log-efficiency axis, droplet-depth-coupled ambient RNA soup, NB overdispersion, and excess structural zeros) AND compute a zero-token-mean, RMS-bounded (`<= 0.25`) latent memory intervention `H` for the frozen cross-attention `PanelVAE` so that both the pooled comparison representation (Identity, State, Context) and full-token gene reconstruction (Expression, within-lineage Contrast) stay jointly accurate.
- **Container & Offline Determinism:**
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` (verified present locally: `64f9c68ca8c8`), preserves default `root` user, sets `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline deterministically on CPU; peak RSS in native Harbor oracle run is **952.97 MiB** (`<= 3072 MiB` budget) and wall-clock verifier execution is **24.22 s** (`24.8×` faster than the `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No Algorithm Leakage / No Trivial Shortcuts:** `environment/CONTRACT.md` specifies the measurement model, input/output contracts, hard invariants, and exact scoring formulas without leaking closed-form inference recipes. Because lineage identity, transcriptional program activities, block-level capture drift, exposure noise, and structural zeros are coupled and latent, trivial plug-in inversion or convex single-pass shortcuts fail.
- **Strong Baseline Discrimination (Verified in Role B `b-controls/`):**
  - `c1_nop`: `0.0` (2/3 cases; fails `F02_boundary_and_determinism`).
  - `c2_standalone_bypass`: `0.0` (2/3 cases; mutating `self.output_proj.bias` caught by `state_digest`).
  - `c3_decoupled_naive`: `0.0` (6/23 cases; fails 5 families / all 12 regimes & all 5 pooled ceilings).
  - `c4_strong_competent_baseline` (EB controls + James-Stein shrunk `track` + capture inversion + ambient subtraction + count-weighted CLR ridge onto 6 lineages × 3 programs + 15-step Adam on `H`): `0.0` (6/23 cases; fails **5 families** / all 12 hidden regimes and all 5 pooled ceilings).
  - `c5_strong_percell_zinb_fixed_nuisance` (50-step PyTorch ZINB MAP over 6 lineages × 3 programs with fixed EB controls and flat prior, `H=0`): `0.0` (22/23 cases; fails pooled Context `0.0223 > 0.0209`).
  - Role A's `strong_competent_baseline` cross-check: `0.0` (20/23 cases; fails `R06` + pooled Identity & State).
- **Oracle Integrity (`solution/solve.sh`):** Cleanly edits only the body of `PanelVAE.intervene` in `/workspace/panel/vae.py`, preserves the exact 20,907-byte immutable prefix, never reads `/tests/`, performs zero file/network I/O, mutates neither inputs nor frozen weights, and is deterministic across call order.
- **Oracle Headroom (`>= 15%` Required):**
  - Pooled headrooms: Identity `27.46%`, State `26.90%`, Context `31.47%`, Expression `24.16%`, Contrast `35.78%` (**min pooled headroom = `24.16%`**).
  - Per-regime headrooms across all 12 regimes × 5 metrics (60 checks): **min regime headroom = `28.30%`** (`R10_sparse_empty_ambient_drift` Expression `0.076006 <= 0.106`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Inspected directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Run | Trial Directory | `verifier/reward.txt` | `result.json` `exception_info` | Verifier Cases | Elapsed | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `bme-244-neurips-sctrilemma-balancing-ident-oracle/bme-244-neurips-sctrilemma-balan__K8rYY9F` | **`1.0`** | `null` | **23 / 23** (all 7 families PASS) | `24.222 s` | `952.97 MiB` |
| **NOP** | `bme-244-neurips-sctrilemma-balancing-ident-nop/bme-244-neurips-sctrilemma-balan__jLHiHEv` | **`0.0`** | `null` | **2 / 3** (`NotImplementedError` caught cleanly) | `0.026 s` | `510.92 MiB` |

All 6 SHA-256 integrity hashes in `tests/run_eval.py` (`__init__.py`, `loss.py`, `modules.py`, `panel.npz`, `weights.npz`, and the `20,907`-byte prefix of `vae.py`) were independently recomputed against `tasks/bme-244-neurips-sctrilemma-balancing-ident/environment/panel/` and matched bit-for-bit.

---

## 6. Ground-Truth Spot-Check (`tests/run_eval.py` vs `environment/CONTRACT.md`)

1. **Readout, Concatenation & Norm Clamping (`score_cohort_exact` L430–454):** Concatenates `[P; Y]` as `float32`, runs isolated pristine `_bme_verifier_panel.encode_panel`, adds `H` in `float32` to the first `N` rows only, runs `readout`, casts to `float64`, verifies finite readouts and `min(Q) > 0`, and normalizes rows by `max(||r||_2, 1e-12)`. Exact 1-to-1 match with `CONTRACT.md`.
2. **State & Expression Metrics (`score_cohort_exact` L458–471):** `State` subtracts each hidden lineage's cohort-mean `E` vector from its cells and computes unweighted RMS; `Expression` computes `sqrt(sum((sqrt(Q) - sqrt(Y))^2) / (2N))`. Exact 1-to-1 match with `CONTRACT.md`.
3. **Within-Lineage Condition Contrast (`score_cohort_exact` L473–485):** Computes `D = log1p(10000 Q) - log1p(10000 Y)`, indexes `donor = block // 4` and `cond = (block % 4) // 2`, filters `(donor, lineage)` pairs with `>= 4` cells in both `cond=0` and `cond=1` (pooling both sublibraries with equal cell weight), takes `mean(D[cond=1]) - mean(D[cond=0])`, and computes unweighted RMS across eligible `(pair, gene)` entries. Exact 1-to-1 match with `CONTRACT.md`.
4. **Hard Return Invariants (`validate_return_contract` L361–389):** Checks 2-tuple of exact `np.ndarray` types, shapes `(N, 72)` and `(N, 4, 24)`, native `float32`/`float64`, finiteness, `P >= 0`, `max(|row_sum(P) - 1|) <= 1e-5`, per-cell `RMS(H) <= 0.25`, and `max(|mean_token(H)|) <= 1e-5` in `float64`. Exact 1-to-1 match with `CONTRACT.md`.

---

## 7. Verdict

All hard gates pass with zero defects, clean anonymity, strong real-BME-systems authenticity grounded directly in the 2026 paper and upstream repo, valid native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts, `>= 24.16%` oracle headroom, and verified strong-baseline failure across multiple hidden families. Approved as **`ready_for_luna`** (`score = 96`).
