# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-221-neurips-thd-bar-topology-hierarchi`

- **Task ID**: `bme-221-neurips-thd-bar-topology-hierarchi` (`T01_BSP`, stack `neuro-signal`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification

| Check | Status | Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2025` (NeurIPS 2025, *THD-BAR: Topology Hierarchical Derived Brain Autoregressive Modeling for EEG Generic Representations*, Wenchao Yang et al.). |
| `paper.pdf` valid PDF on disk | **PASS** | `14,454,399` bytes, `PDF document, version 1.5` (`%PDF-1.5`), SHA-256 `426f2825...080fe153` matches `PROVENANCE.md`. |
| `paper.txt` >= 14,000 chars | **PASS** | `85,804` bytes, SHA-256 `398ddc08...18e62e0b` matches `PROVENANCE.md`; spot-checked `§2.1`, `§2.2`, `§2.3`, `Algorithm 1`, `Algorithm 2`, and `Figure 9: Brain Topology Hierarchy (BTH)` directly in `paper.txt`. |
| `PROVENANCE.md` mapping | **PASS** | Maps concrete paper sections/equations/algorithms (`§2.1–§2.4`, Eqs. 1–6, Figs. 3–11, Algs. 1–2, App. D/H) to concrete upstream modules (`model/standard_1020_chorder.py`, `model/norm_ms_quantizer.py`, `model/model_msvq_wo_ema.py`, `dataset4BAR_mix.py`, `model/model_GPT4BAR_mix.py`). |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` = `a7d86eb307b7f8f1df1884a31910b27e68effdfb` (exact match with `seed_spec.json` and `PROVENANCE.md`). |
| Substantive upstream code integration on critical execution path | **PASS** | `environment/model/standard_1020_chorder.py` is byte-for-byte identical (`diff` = 0 lines) to lines 1–119 of `upstream-repo/model/standard_1020_chorder.py` (90-channel 10-20 montage and 5-scale anatomical hierarchy `1→3→12→36→90`). `environment/model/norm_ms_quantizer.py` retains `Phi`, `NormMSVectorQuantizer`, `group_chans_by_mean`, and `expand_chans_by_copy` from `upstream-repo/model/norm_ms_quantizer.py`, directly driving `decode()` and `regional()` on every packet. Role B verified `ctrl2_standalone_bypass` fails `0.0` (12/30). |

---

## 2. Day-1 Anonymity & Environment Hygiene Check

- **Zero Provenance / Paper Leaks**: Recursive case-insensitive grep across the entire `tasks/bme-221-neurips-thd-bar-topology-hierarchi/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 matches** for paper title, acronym (`THD-BAR`), author names, venue (`NeurIPS`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, proceedings hash, or commit SHA.
- **Zero Local / Infrastructure Leaks**: **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`), symlinks, hidden files, or archive blobs inside `tasks/bme-221-neurips-thd-bar-topology-hierarchi/`.
- **Public File Integrity**: All 8 SHA-256 digests in `PUBLIC-HANDOFF.md` and all 3 integrity SHA-256 constants in `tests/evaluate.py` (`model/__init__.py`, `model/standard_1020_chorder.py`, and fixed prefix of `model/norm_ms_quantizer.py` through `    # Editable streaming encoder\n`) verified exact match.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, and **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic BME Computation**: Genuine streaming multichannel 10-20 scalp EEG reconstruction at 200 Hz over the upstream 5-scale anatomical hierarchy (`1→3→12→36→90` channels, `142` discrete latent sources) with center-tap `Phi` residual refinement, moving electrical pickup interference, heterogeneous contact noise `sigma`, orthogonal white background noise (`1.5 µV`), arbitrary channel arrival ordering, and rolling/burst/full-cap (`M = 0`) amplifier outages. Neither an offline JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**: `environment/Dockerfile` builds cleanly offline from authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, and peaks at `554.8 MiB` RSS (well within the `<= 3072 MiB` budget).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Recipe Leak & Non-Triviality**: `CONTRACT.md` defines only the physical/probabilistic forward law, interface, physical bounds, and scoring metrics — it does not leak the inference algorithm (exact bottom-up hierarchical elimination into a 1,875-state `(u, r, z0, z1, z2)` causal forward filter + top-down posterior marginalization and exact 3,125-path expected band amplitude computation). The naive joint space (`3 × 5^142`) is completely intractable without exploiting the anatomical tree structure.
- **100% Fairness & Headroom**: Every requirement, unit (`µV`, `µV²`), coordinate/ordering convention (`standard_1020`, `ms_ch_dict` scales 0–4), physical invariant (simplex `P`, `A in [0, 100]`, Jensen lower bound `||D|| - 1e-6 <= A`, triangle upper bound `A <= sum_s E_P[||e_s||] + 1e-6`), metric formula, and inclusive unrounded float64 ceiling in `tests/evaluate.py` matches `instruction.md` + `environment/CONTRACT.md` verbatim. Pooled oracle headrooms are `17.58%`–`22.25%` (all `>= 15%`); worst per-regime headrooms across all 12 regimes are `20.74%`–`31.16%`. Zero host-load microbenchmarks.
- **Strong Competent Baselines Fail `0.0`**: Verified directly in `authoring/.../b-controls/control_matrix_results.json`:
  - `ctrl1_nop`: `0.0` (`4/6`)
  - `ctrl2_standalone_bypass`: `0.0` (`12/30`, fails sensitivity + `12/12` regimes + all 5 pooled axes)
  - `ctrl3_decoupled_myopic_spatial` (exact 5-scale spatial BP + exact pickup + exact `A`, memoryless): `0.0` (`15/30`, fails `12/12` regimes + 3 pooled axes)
  - `ctrl4_decoupled_no_pickup` (exact 5-scale spatial BP + exact `(r,z)` temporal tracking + exact `A`, no pickup): `0.0` (`17/30`, fails `9/12` regimes + 4 pooled axes)
  - `ctrl5_strong_competent_fact_mapu` (exact 5-scale spatial BP + factorized temporal tracking + MAP pickup subtraction + Jensen `||D||`): `0.0` (`19/30`, fails `8/12` regimes across 4 regime families + 3 pooled axes: `WF=18.53 > 18.15`, `AMP=11.95 > 10.84`, `OB=0.240 > 0.187`)
  - `ctrl6_strong_competent_meanfield` (8-iter coordinate-ascent mean-field VI over 142 nodes + pickup + temporal tracking + variance-corrected `A`): `0.0` (`13/30`, fails `12/12` regimes + all 5 pooled axes)
- **Clean Oracle (`solution/solve.sh` + `solution/encoder.inc`)**: Appends a clean 95-line NumPy causal hierarchical exact filter after `# Editable streaming encoder`, never accesses `/tests/`, and agrees to 6 decimal places with Role B's blindly implemented `independent_exact_bayes` reference on all 5 pooled metrics.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected Role B's native Harbor 0.28.0 job artifacts (both executed at `2026-12-30T11:18–11:19Z`, strictly after the latest task file modification at `2026-12-30T11:13:05Z`):

- **Oracle (`bme-221-neurips-thd-bar-topology__fMrY4it`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `reward_valid = true`
  - `verifier/results.json`: `30/30` passed across all 8 families (`F1`–`F8`), `elapsed_sec = 26.185` (`22.9×` margin vs 600s timeout), `peak_rss_mib = 554.8 MiB <= 3072 MiB`, `causality/determinism/state-reset diffs = 0.00e+00`, `perm_diff = (P:8.33e-16, A:5.33e-15)`.
  - Pooled metrics: `waveform = 14.626930` (`19.41%` headroom), `local_contrast = 7.324183` (`22.25%`), `amplitude = 8.523655` (`21.37%`), `token_brier = 0.379124` (`17.58%`), `outage_brier = 0.148390` (`20.65%`).
- **Nop (`bme-221-neurips-thd-bar-topology__kAveam6`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `exception_info = null`, `reward_valid = true`
  - `verifier/results.json`: `4/6` passed (`2` failed cleanly on `NotImplementedError`), `elapsed_sec = 0.016`.

---

## 6. Independent Ground-Truth Mathematical Spot-Checks (`tests/evaluate.py` vs `CONTRACT.md`)

Executed inside an offline `bmebench-base-neuro-signal:arm64` container directly comparing `environment/model/norm_ms_quantizer.py`, `environment/CONTRACT.md`, and `tests/evaluate.py`:

1. **Multiresolution `decode()` & `Phi` center-tap identity**: `NormMSVectorQuantizer.decode`, `ReferenceReceiver.decode`, and analytic `(b + kernels[s] @ b) / 2` summation over the 5-scale hierarchy agree to `max|D_env - D_ref| = 0.0` and `max|D_env - D_analytic| = 8.88e-16`, with `ms_ch_dict['ch_lst_scale4']` leaves matching `standard_1020` order identically.
2. **Orthogonal bank & waveform power `1/2` factor**: Even at near-Nyquist frequencies `(81, 89, 97)` Hz, `max|bank @ bank.T - 100*I| = 2.12e-13`, time-domain MSE `mean((D@bank - C@bank)^2)` equals coefficient loss `mean(sum((D - C)^2, -1)) / 2` to `8.88e-16`, and orthogonal complement noise satisfies `max|w_perp @ bank.T| = 1.05e-13`.
3. **Local contrast residual `R` & all 60 hidden recording preconditions**: `ReferenceReceiver.local_contrast_residual` matches manual scale-2 group demeaning to `4.44e-16`. Every single generated recording across all 12 regimes × 5 recordings satisfies `T <= 32`, constant `(book, kernels)` per recording, strictly positive normalized transition rows, orthogonal norm-100 `bank`, positive `sigma`, distinct `names`, and `>= 1` genuinely fully missing zone outage event per recording.

---

## 7. Final Decision

All mandatory Iron Law, authenticity, anonymity, fairness, discrimination, and Harbor 0.28.0 receipt gates pass cleanly with **0 defects** and score **`96 / 100`**. Approved as **`ready_for_luna`**.
