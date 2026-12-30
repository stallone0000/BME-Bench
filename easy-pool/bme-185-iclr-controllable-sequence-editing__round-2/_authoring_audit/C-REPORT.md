# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

**Task ID:** `bme-185-iclr-controllable-sequence-editing` (`T11_BHI`, `neuro-signal`)  
**Verdict:** `ready_for_luna`  
**Audit Score:** **96 / 100**  
**Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding

- **Paper metadata (`seed_spec.json`):** `pub_year = 2026` (`in (2025, 2026)`), venue `ICLR`, paper URL `https://arxiv.org/pdf/2502.03569v3.pdf`, repo URL `https://github.com/mims-harvard/clef`, pinned `head_sha = 5fd73f9e77d07f27446b024185c40c5dbefe093a`.
- **On-disk full-text verification:**
  - `authoring/.../paper.txt`: present, **140,998 chars** (`>= 14,000` chars).
  - `authoring/.../paper.pdf`: present, **4,033,640 bytes**, valid PDF (`%PDF-1.7` header).
- **Provenance mapping (`PROVENANCE.md`):** Maps concrete Paper Sections/Equations (§§3.1–3.3, 4.2, 5.1–5.6, Eqs. 1–5, Appendices A–F) directly to pinned upstream source files (`model/model.py`, `model/model_utils.py`, `model/edit.py`, `model/train.py`, `data_prep/create_counterfactual_cohort.py`), all confirmed present in `upstream-repo/` at exact commit `5fd73f9e77d07f27446b024185c40c5dbefe093a`.
- **Substantive critical-path integration:** `environment/model.py` directly vendors the upstream causal transformer and masked-mean rate decoder (`SinusoidalPositionalEmbedding`, `DateTimeEmbedding`, `TransformerEncoder`, `LabModel.extract_pad_mask`, `extract_date_by_index`, `calc_time_delta`, `encode_inputs`, `inference_edit`) with frozen calibrated weights in `environment/panel.npz`. The hidden verifier enforces frozen prefix/suffix byte SHA-256, `panel.npz` SHA-256, frozen method bytecode hashes, bit-for-bit `state_dict` immutability, and a live `concept_act` forward hook requiring `>= N * T` rows per `simulate` call (`standalone-bypass == 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Automated full-tree scan** across every file in `tasks/bme-185-iclr-controllable-sequence-editing/` (including `instruction.md`, `task.toml`, `environment/**`, `panel.npz` zip headers and raw bytes, `solution/**`, and `tests/**`):
  - **0 hits** for paper title, authors, venue, DOI, arXiv/bioRxiv IDs, upstream repo name/URLs (`github.com`, `gitlab.com`, `mims-harvard`, `clef`, `TransformEHR`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` check:** `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic BME clinical-informatics & bioinstrumentation inverse problem:** Combines upstream neural clinical laboratory sequence editing (8 physiological lab channels with explicit clinical reference scales, temporal calendar embeddings, condition fusion, and two-branch counterfactual replay) with a coupled paired-port clinical analyzer physical model:
  - Unobserved binary paired inlet valve switching (12 switches per pair across 3 irreversible 4-visit releases),
  - Chamber carryover (`retain`), nonlinear saturable Langmuir wall capture/elution kinetics (`uptake`, `elute`, capacity `0.45`, verified paired mass conservation to `1e-12`), and cross-port outlet exchange (`exchange`),
  - Concentration-dependent balanced quartet calibration bridges (`bias`, `slope`) with shared 6-bridge bank references and cross-release links (`±0.009`).
- **Dockerfile & runtime hygiene:** `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=TORCH_NUM_THREADS=2`, runs 100% offline, is strictly deterministic (`max_diff = 0.000e+00`), and uses `815.23 MiB` peak worker RSS (`<= 3072 MiB`).
- **Solution cleanliness:** `solution/solve.sh` and `solution/inverse.py` read no verifier files, contain zero `/tests/` references, clear within-study `_filter` state at `T == 12` and on probes (`n <= 8`) so cross-study isolation holds (`max_diff = 0.000e+00`), and pass all frozen-model and immutability checks.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Non-triviality & anti-shortcut:** Hybrid discrete-continuous inverse estimation over unobserved valve routes, nonlinear Langmuir surface memory, correlated Gaussian edits, and coupled balanced quartet calibration states across irreversible release blocks. `environment/CONTRACT.md` specifies the forward law, study instrument distribution, and scoring rules cleanly without leaking closed-form solver recipes.
- **Ground-truth spot-checks (`tests/verify.py`, `tests/worker.py`, `tests/cohorts.py` vs `environment/CONTRACT.md`):**
  1. **Integrity hashes:** Independently recomputed SHA-256 of starter `environment/model.py` prefix (`04891583...27bf66d`), suffix (`1a4e6d66...1376e6b`), and `environment/panel.npz` (`e69a2926...2abd962a`); all three match `verify.py` and `cohorts.py` exactly.
  2. **Generative bounds & bridge topology:** Verified all 6 regimes in `cohorts.py` stay strictly inside `CONTRACT.md` ranges (`history in [0.61, 1.62]`, `dt in 1..48h`, `edit_sigma in [0.070, 0.081]`, `rho in [0.60, 0.76]`, `retain in [0.08, 0.42]`, `uptake in [0.07, 0.39]`, `elute in [0.10, 0.64]`, `exchange in [0.07, 0.315]`, `sigma in [0.004, 0.010]`, 10 nominal `0.030` + 2 weak `0.0045` bridges per release, 6-position `±0.043` bank reference on labs 3–7, `±0.009` cross-release link).
  3. **Scoring formulas & ceilings:** Verified `verify.py` `CEILINGS`, regime classification (`exchange > 0.23` -> `high_exchange`, else `retain > 0.30` -> `elevated_retention`, else `standard`), irreversible block commitment (`u_rel[:, 4*rel:4*(rel+1)]`, `s_rel[:, 48*rel:48*(rel+1)]`), error arrays (`diff(v-U)` across release boundaries without wraparound, `log(P/Y)` on 0–2 & 3–7, `log(P/Q) - log(Y/A)` across all 8 channels, `s - S_full`), and pooled RMS across the 6 regime scores match `CONTRACT.md` verbatim.
- **Fair oracle headroom:** Minimum headroom across all 35 continuous SLAs on Role B's hidden suite is **16.31%** (`pooled log(P/Y) 3–7`, range `16.31%–35.02%`), satisfying `>= 15%`.
- **Discrimination verified on disk (`authoring/.../b-controls/r2/`):**
  - `c1_nop`: `0.0` (probe 1 `NotImplementedError`)
  - `c2_standalone_bypass`: `0.0` (anti-bypass `concept_act` hook `0 < 8` rows)
  - `c3_decoupled_static_naive`: `0.0` (fails all 5 axes, `3.13x–20.92x` limit)
  - `c4_strong_competent_baseline`: `0.0` (exact replay/kinetics + 16-state valve search + GN `U` + single-bridge coordinate sweep `S`; fails all 5 axes, `2.46x–5.19x` limit)
  - `c5_strong_no_surface_kinetics`: `0.0` (full joint solver minus Langmuir uptake/elution; fails all 5 axes, `2.16x–5.64x` limit)
  - `c6_r1_winner_archived`: `0.0` (archived Round 1 `gpt-6.2-sol medium` winner; fails all 5 axes, `3.13x–15.96x` limit)
  - Role A's independent `A-REPORT.md` also confirmed a Gaussian-route strong baseline fails all 6/6 regimes (`0.0`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Both Role B native Harbor 0.28.0 runs executed after the latest file modification timestamp (`16:31:01` local) with identical `task_checksum = 5a388a8699d771357c675d77610623a6bbe768d8e7536494035473b01f1554a4`:

| Trial | Reward | `exception_info` | `reward_valid` | Hidden Checks | Elapsed | Peak Worker RSS |
|---|---:|---|---:|---:|---:|---:|
| `bme-185-iclr-controllable-sequence-editing-oracle` (`...__6oE4ZK5`) | **1.0** | `null` | `true` | **61 / 61** | **52.93 s** (`11.3×` budget) | **815.23 MiB** |
| `bme-185-iclr-controllable-sequence-editing-nop` (`...__EC4qbcX`) | **0.0** | `null` | `true` | **5 / 7** (clean fail) | **0.83 s** (verifier) | **491.49 MiB** |

All gates pass with zero defects. **Approved as `ready_for_luna`.**
