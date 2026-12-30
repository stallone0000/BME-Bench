# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-195-naturemethod-tissue-reconstruction` (Round 1)

**Verdict:** `ready_for_luna`  
**Audit Score:** **97 / 100**  
**Real Defects:** **0**  
**Harbor Receipts Verified:** `oracle = 1.0` (50/50 checks, 0 exceptions, `63.294 s`, `599.87 MiB`), `nop = 0.0` (3/5 checks, 0 exceptions)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication metadata (`seed_spec.json`):** *Tissue reconstruction with generative AI*, *Nature Methods*, `pub_year = 2026`, `doi = 10.1038/s41592-026-03332-2`.
- **Full-text artifacts on disk:**
  - `authoring/bme-195-naturemethod-tissue-reconstruction/paper.pdf`: valid PDF 1.7 (`22 pages`, `17,156,063 bytes`).
  - `authoring/bme-195-naturemethod-tissue-reconstruction/paper.txt`: `129,176 chars` (`>= 14,000` requirement). Spot-checked lines 75–105 and 2875–2950 (Corruption Eqs. 13–15 and Denoising transition): exact match to `PROVENANCE.md`.
- **Upstream repository pinning & integration:**
  - `authoring/bme-195-naturemethod-tissue-reconstruction/upstream-repo/` verified at exact commit `64f10eb55a4cdc862c0535051a1fe042ab2ceadc` (`git rev-parse HEAD`), matching `seed_spec.json` and `PROVENANCE.md`.
  - All 12 upstream files cited in `PROVENANCE.md` (`models/model.py`, `models/transformer.py`, `models/self_attention.py`, `models/layers.py`, `metrics/loss_function.py`, `utils/diffusion_model/diffusion/diffusion_utils.py`, `utils/diffusion_model/diffusion/noise_model.py`, `utils/data/load.py`, `utils/diffusion_model/sample/sample.py`, `metrics/evaluation_statistics.py`, `configs/experiment/MERFISH_mouse_cortex.yaml`, `example/example_result/metadata_true.csv`) verified present on disk.
  - Substantive critical-path code integration verified via `extract.py` AST slice into immutable `environment/models/sampling.py` (`remove_mean_with_mask`, `cosine_beta_schedule_discrete`, `NoiseModel`, `sample_zs_from_zt`, `iterate_sampling`), wired through `environment/models/engine.py` (`Section`, `inputs`), `environment/models/self_attention.py` (`SelfAttention`), and `environment/models/model.py` (`Model`), evaluated over all 3,780 biological nuclei from upstream `metadata_true.csv` (`tests/geometry.csv`).
  - `standalone-bypass` (`c2_standalone_bypass`) fails with `reward = 0.0` (12/50, failing `self_attention_instantiated_and_used` plus all metric and replay families).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`):** Regex scan for paper title, authors, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab/EPFL URLs, method/dataset names (`luna`, `merfish`, `slide-tags`), local usernames, hostnames, storage paths, and mirror URLs returned **0 matches**.
- **Entire task directory (`tasks/bme-195-naturemethod-tissue-reconstruction/`):** Scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua`, `hf-mirror`) returned **0 matches**.
- **`task.toml`:** `author_name = "BME-Bench"`, no `[verifier.environment]`, clean limits (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Public handoff integrity:** All 10 SHA-256 digests in `PUBLIC-HANDOFF.md` match current files in `tasks/bme-195-naturemethod-tissue-reconstruction/` byte-for-byte.
- **License hygiene:** Upstream MIT copyright notice is isolated strictly to verifier-only `tests/LICENSE` (outside agent container).

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Domain authenticity:** Genuine closed-loop spatial transcriptomics tissue reconstruction inverse problem grounded in the upstream reverse-diffusion coordinate sampler and 3,780-nucleus biological tissue layout (`tests/geometry.csv`). Solvers must jointly infer reference coordinates `R`, displaced states `B = H_1(R + U)` and `C = H_2(R - kU)`, unit-determinant shear deformations `H_1, H_2` from noisy scan calibrations, latent query avidities `V`, irreversible depletion coupling `L_2 = (1 - 0.45 A) f(B, P_5, 0.8w)`, bistochastic barcode spill (`mix`) across panel and both captures, finite Binomial bin saturation, and exact reverse-diffusion `1 -> 0` terminal transition inversion.
- **Dockerfile & runtime hygiene (`environment/Dockerfile`):**
  - Uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets CPU thread hygiene (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), copies only `models/`, `CONTRACT.md`, and `smoke.py`.
  - Independently executed `cd /workspace && python3 smoke.py` inside `bmebench-base-compbio-gpu:arm64` with `--network=none`: returned `Interface OK` cleanly.
  - Memory footprint well within budget: combined peak RSS `599.87 MiB <= 3072 MiB` (`grader 43.95 MiB + worker 555.92 MiB`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit (PASS)
- **Anti-shortcut & no recipe leakage:** `CONTRACT.md` specifies exact generative equations, precision/tie-break rules, and evaluation ceilings without disclosing solver algorithms (e.g., Schur-complement molecular GP gradients, Fisher curvature Laplace approximation, conditional mode relocation, inverse-shear adjoints, or coupled L-BFGS-B reparameterizations).
- **Solution cleanliness (`solution/solve.sh`, `solution/encoder`, `solution/readout`):** Verified 0 references to `/tests/`, `geometry.csv`, verifier code, or frame inspection; solves strictly from supplied `section` and causally released `frame.captures`.
- **Wrong-control discrimination (verified directly from `b-controls/out_r1_*`):**
  - `c1_nop`: `reward = 0.0` (3/5, `workspace_integrity` fail).
  - `c2_standalone_bypass`: `reward = 0.0` (12/50, fails `self_attention_instantiated_and_used`, all 6 regimes, pooled, replay).
  - `c3_decoupled_naive`: `reward = 0.0` (15/50, fails all 6 regimes and pooled).
  - `c4_strong_competent_baseline`: `reward = 0.0` (29/50, `135.565 s`). Inspected `r1_c4_strong_competent_baseline/self_attention.py` and `model.py`: genuinely competent solver implementing exact GP-LVM panel MAP with exact `mix`/`warp`/`kind`/`lane`/`read`, exact Binomial+`mix` likelihoods, exact `1->0` reverse-diffusion inversion, and exact recoil cancellation, differing only by decoupled sequential passes and OLS scan shears. Passes integrity, runtime, `SelfAttention`, all 5 replay checks, and pooled `illumination_loss` (`0.15297 <= 0.187`) & `broad_tracking` (`0.01291 <= 0.0138`), yet fails **all 6 hidden regimes** and 3 pooled axes (`recoil_tracking = 0.01298`, `reference_localization = 0.00899`, `contact_loss = 0.05743`).
  - `c5_r0_archived_winner`: `reward = 0.0` (15/50, `263.382 s`). Round-0 winning strategy fails all 6 regimes and all 5 pooled axes (`0.2608 / 0.11777 / 0.25476 / 0.22087 / 0.53349`), confirming decisive Round-1 hardening.

---

## 5. Ground-Truth Spot-Check (`CONTRACT.md` vs `tests/`) (PASS)
Executed an independent Python verification inside `bmebench-base-compbio-gpu:arm64` (`--network=none`) covering all 240 hidden sections (`6 regimes × 40 sections`) and key mathematical definitions:
1. **All 240 hidden sections (`tests/hidden_regimes.py`):** Confirmed `72 <= M <= 92`, `104 <= Q <= 120`, `100 <= G <= 124`, exact `float64`/`int64` dtypes and scalar shapes, nonsingular `warp`, target bounds `[-1, 1]^2` for `anchor, R, B, C`, doubly-stochastic nonnegative `mix` with `diag >= 0.64` and `<= 1` off-diagonal partner per index across panel/broad/narrow, and 100% exact recoil-class classification (`sqrt(2) * k * sigma > 2 * w`) matching `REGIME_CEILINGS`.
2. **`contact_loss` squared-distance & tie-break check:** Verified `argsort(d2, kind="stable")[:, :8]` breaks exact distance ties by smaller query index and returns `0.0` on exact identity, matching `CONTRACT.md` verbatim.
3. **Unit-determinant shear bijection & reverse-diffusion arithmetic:** Verified exact analytical inversion of `apply_shear` to `1e-14` and verified `Section.run` matches `CONTRACT.md`'s `Y_s = o + a (Y_t - o) + b (P_t - o)` recursion to `1e-14` across all 8 steps.
4. **Ceilings & tolerances (`tests/limits.py`):** Verified 1-to-1 exact numerical parity with `CONTRACT.md` for all 5 pooled ceilings, 6 per-regime ceilings (including low/high recoil split `0.01164` / `0.01258`), replay tolerances (`1e-9`, `0.002`, `1e-6`), and resource caps (`570 s`, `3072 MiB`, `2` Torch threads).

---

## 6. Verified Native Harbor 0.28.0 Receipts (PASS)
- **Freshness check:** Latest task file modification (`tests/hidden_regimes.py`) at `2026-12-30 17:57:09 +0800`; Harbor `oracle` completed `17:58:34 +0800` and `nop` completed `17:58:59 +0800`, both with matching `task_checksum = 81e25f05ac86c0fc833684cebe10d9bfdb0ccc7d63bf589d65b1afde22702d50`.
- **Oracle (`bme-195-naturemethod-tissue-reco__AT5EjBp`):**
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `50 / 50` passed across all 10 families; `wall_sec = 63.294 s` (`9.48×` below `600 s` timeout), `combined_rss_mib = 599.87 MiB` (`<= 3072 MiB`).
  - Pooled oracle headroom: `illumination_loss` **18.73%** (`0.15197 <= 0.187`), `broad_tracking` **16.34%** (`0.01154 <= 0.0138`), `recoil_tracking` **15.70%** (`0.00965 <= 0.01145`), `reference_localization` **31.12%** (`0.00406 <= 0.0059`), `contact_loss` **24.95%** (`0.03843 <= 0.0512`).
  - Minimum per-regime headroom across all 30 regime SLAs: **15.29%** (`R2_heavy_barcode_spill/recoil_tracking: 0.00986 <= 0.01164`), all `>= 15%`.
  - Verified replay/invariance/causality receipt values: `repeat_determinism = 0.0`, `kind_lane_renaming_invariance = 0.0`, `anchor_query_reversal_equivariance = {P8: 6.47e-15, P5: 3.62e-9, P2: 1.17e-4, F: 8.86e-5}` (all `<= 0.002`), `broad_causality` (`P8=0.0`, `P5=0.02575 > 1e-6`), `narrow_causality` (`P8..P5=0.0`, `P2=0.01829 > 1e-6`), `self_attention_instantiated_and_used` (`247/247` active, `243` distinct fingerprints). *(Minor cosmetic note: `B-REPORT.md` quoted slightly different replay diff decimals from an earlier calibration pass, while all 30 regime metrics, 5 pooled metrics, wall time, RSS, and pass/fail verdicts match `oracle/verifier/results.json` identically.)*
- **Nop (`bme-195-naturemethod-tissue-reco__ZayAPjS`):**
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `3 / 5` passed (`workspace_integrity_failed`).

---

## Final Decision
All hard-reject gates pass cleanly with zero defects, strong Round-1 discrimination (including defeating both a strong competent baseline and the archived Round-0 winner), verified contract-verifier mathematical parity across all 240 hidden sections, and fresh native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`). Approved as **`ready_for_luna`** (score **97/100**).
