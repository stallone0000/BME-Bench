# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-185-iclr-controllable-sequence-editing` (Round 1)

**Verdict**: **APPROVE (`ready_for_luna`)**  
**Audit Score**: **96 / 100**  
**Real Defects**: **0**  
**Task**: `bme-185-iclr-controllable-sequence-editing` (`T11_BHI`, stack `neuro-signal`, CPU-only offline)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

- **Seed & Paper Provenance**:
  - `seed_spec.json` confirms `pub_year = 2026` (*Controllable Sequence Editing for Biological and Clinical Trajectories*, ICLR 2026, `arXiv:2502.03569v3`, 9 March 2026).
  - `authoring/bme-185-iclr-controllable-sequence-editing/paper.pdf` exists on disk (`4,033,640` bytes, valid `%PDF-1.7` header).
  - `authoring/bme-185-iclr-controllable-sequence-editing/paper.txt` exists on disk (`142,120` chars, well above the `14,000`-char minimum) and matches the ICLR 2026 paper verbatim.
  - `PROVENANCE.md` maps concrete Paper Sections, Equations, and Appendices (§3.1, §3.2 Eqs. 1–3, §3.3, §§4.2, 5.1–5.6, Appendices A.3, B, C.2–C.4, D.1–D.3, F) to exact pinned upstream files (`model/model.py`, `model/model_utils.py`, `model/edit.py`, `data_prep/create_counterfactual_cohort.py`, `model/train.py`) and explicitly documents the Round 1 synthetic instrument extensions.
- **Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` exists at exact verified HEAD `5fd73f9e77d07f27446b024185c40c5dbefe093a` (`https://github.com/mims-harvard/clef`).
  - Cross-checking `tasks/.../environment/model.py` against `upstream-repo/model/model.py` confirms direct substantive integration of the upstream `CLEF` architecture (`LabModel`, `TransformerEncoder`, `DateTimeEmbedding`, `SinusoidalPositionalEmbedding`, `extract_pad_mask`, `extract_date_by_index`, `calc_time_delta`, `encode_inputs`, `inference_edit`) with frozen weights in `environment/panel.npz`.
  - Critical-path execution is rigorously enforced by byte-exact SHA-256 verification of `panel.npz` and the prefix/suffix of `model.py`, Python AST anti-shadowing of all 6 frozen `LabModel` methods, and a live forward hook on `net.concept_act` requiring `>= N * T` rows per `simulate` call (`ctrl2_standalone_bypass` failed with `reward = 0.0`).

---

## 2. Day-1 Anonymity, Zero Provenance Leak & Container Hygiene

- **Automated Anonymity & Leak Scan**:
  - Full scan across every file in `tasks/bme-185-iclr-controllable-sequence-editing/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 hits** for paper title, author names, venue (`ICLR`), arXiv/bioRxiv IDs, DOIs, GitHub/GitLab/HTTP(S) URLs, upstream acronyms (`CLEF`, `TransformEHR`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/panel.npz` archive entries contain solely the 29 `.npy` parameter arrays with no zip comments or provenance metadata.
  - All 7 SHA-256 digests in `PUBLIC-HANDOFF.md` match the current agent-visible files verbatim.
- **`task.toml` & `Dockerfile`**:
  - `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and contains **no** `[verifier.environment]`.
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets deterministic 2-thread env vars (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering System**:
  - Combines longitudinal clinical laboratory counterfactual sequence editing through the frozen neural `LabModel` with a coupled two-port microfluidic analyzer observation model: multi-visit specimen pooling (`mix`), persistent per-channel fluid retention (`retain`), downstream equal-volume port cross-talk (`exchange`), concentration-dependent calibration offsets (`bias + L * slope`), discrete balanced 4-coordinate bridges (`(+1,+1,-1,-1)` permutations) with overlapping 6-bridge bank reference responses and cross-release links, and causal 3-release irrevocable commitment (`T = 4, 8, 12`).
  - Strictly offline, deterministic (`du = ds = dP = dQ = 0.0 <= 1e-10`), peak worker RSS `795.41 MiB <= 3072 MiB` (3 GiB), and `13.45 s` verification time (`44.6x` under `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **No Shortcut / No Recipe Leak**:
  - The coupled nonlinear autoregressive neural rollout + persistent fluidics + discrete balanced combinatorial bridge inference under causal 3-release commitment is neither self-fuzzable nor a trivial convex KKT problem.
  - `environment/CONTRACT.md` specifies all interfaces, physical/observation equations, units/scales, distributions, hard checks, and inclusive scoring limits without leaking the reference solver's algorithmic recipe (e.g., Schur marginalization of paired edits, zero-sum quartet projection, or ordered triangular beam decoding).
- **100% Fairness & Oracle Headroom**:
  - Every tested requirement, bound, metric formula, regime classification, and inclusive limit in `tests/` matches `instruction.md` + `environment/CONTRACT.md` verbatim.
  - Minimum oracle headroom across all 55 scoring inequalities (50 cohort + 5 pooled) is **`+16.03%`** (`cohort_07_hc_severe_port_crosstalk.indirect`). Pooled headrooms are `+23.96%` (`diff`), `+22.49%` (`direct`), `+16.25%` (`indirect`), `+26.16%` (`contrast`), and `+29.36%` (`calib`) — all well above the `>= 15%` fairness threshold with zero host-load microbenchmarks.
- **Role B Wrong-Control & Round-0 Winner Discrimination**:
  - Verified directly from `authoring/.../b-controls/r1/` logs that all 7 wrong controls score `0.0`:
    - `ctrl1_nop` (`0.0`, `NotImplementedError`)
    - `ctrl2_standalone_bypass` (`0.0`, caught by `concept_act` hook with `0 < N*T` rows)
    - `ctrl3_decoupled_fluid_naive` (`0.0`, fails all 5 metrics on Cohort 0)
    - `ctrl4_strong_continuous_gn` (`0.0`, exact Gauss-Newton + zero-sum continuous bridge prior fails all 5 metrics on Cohort 0)
    - `ctrl5_strong_uncoupled_discrete` (`0.0`, exact Schur marginalization + single-bridge exact 6-state discrete posteriors fails all 5 metrics on Cohort 0)
    - `ctrl6_single_bank_coupled` (`0.0`, exact Schur marginalization + exact `6^5` single-bank enumeration fails **all 10 cohorts across all 5 scored cohort families** and all 5 pooled metrics)
    - `ctrl7_r0_winner` (`0.0`, Round 0 `gpt-6.2-sol medium` winning strategy passes all 5 probes with `replay_err <= 8.9e-16` and fails all 5 metrics on Cohort 0 with `-107.7%` to `-667.8%` headroom)
- **Clean Reference Solution**:
  - `solution/solve.sh` and `solution/inverse.py` only edit between `# BEGIN EXTENSION` / `# END EXTENSION` in `/workspace/model.py`, call `net.inference_edit`, never read `/tests/`, and contain no shortcuts or cheats.

---

## 5. Verified Native Harbor 0.28.0 Receipts

Inspected Role B's native Harbor 0.28.0 artifacts directly (no redundant re-run required):

| Job | Path | `reward.txt` | `exception_info` | Cases Passed | Elapsed | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| `oracle` | `synth/b-verify-jobs/bme-185-iclr-controllable-sequence-editing-oracle/bme-185-iclr-controllable-sequen__PmPmdhj` | `1.0` | `null` | `17 / 17` (all 7 families) | `13.446 s` | `795.41 MiB` |
| `nop` | `synth/b-verify-jobs/bme-185-iclr-controllable-sequence-editing-nop/bme-185-iclr-controllable-sequen__FxEDvYK` | `0.0` | `null` | `1 / 2` (`NotImplementedError`) | `0.028 s` | `505.86 MiB` |

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Two-Port Fluid Law (`hidden_cohorts.py:ref_fluid_forward`)**: Verified chamber initialization `H = ones(N, 8)`, pool `F[i,m] = sum_t mix[i,m,t] * Y[i,t,c]`, active-channel update `H_new = retain * H_old + (1 - retain) * F`, downstream symmetric exchange `R = (1 - ex) * H_new + ex * H_pair` using updated `H_new` of both paired ports without mutating stored `H`, and persistence across all 60 assay rows across releases. **Exact match.**
2. **Causal 3-Release Slicing & Irrevocable Commitment (`slice_release_batch`, `audit_scored_cohort`, `verify_submission.py`)**: Verified prefixes `(T, M, K) = (4, 20, 48), (8, 40, 96), (12, 60, 144)`, zero trailing columns in older `mix`/`bias`/`slope` rows, Cholesky leading principal block invariance, irrevocable slicing of `u_r[:, -4:, :]` and `s_r[:, -48:]`, and final two-branch replay `Y(v_comm)` and `Y(keep * v_comm)`. **Exact match.**
3. **Study Instrument & Shared Bank Reference Bridges (`generate_scored_cohort`)**: Verified `1–48h` gaps, `[0.61, 1.62]` history with complete last draw, AR(1) correlated edit factor (`0.39, 0.53, 0.23` with coordinated channel-1 sign flip), 5 assays/visit (labs `0,1,2`, extra `0–2`, one `3–7`), 10 nominal `0.022` + 2 weak `0.0045` bridges per release, 5 distinct positions per coordinate, 6-bridge bank shared `6x4` `±0.043` reference pattern on labs `3–7`, and `±0.009` prior-release links for `r > 0`. **Exact match.**
4. **Scoring Formulas, Regime Thresholds & Artifact Hashes (`score_cohort`, `cohort_limits`, `verify_submission.py`)**: Verified all 5 RMSE definitions (including release-boundary first differences, `D_true` evaluated at `L_true` with committed `s`, and inclusive `<=` comparisons without rounding), High Carryover (`retain > 0.30` or `exchange > 0.23`), Low Keep (`mean(keep) < 0.45 -> contrast = 0.00932`, pooled unchanged), and exact SHA-256 digests (`PANEL_SHA256`, `MODEL_PREFIX_SHA256`, `MODEL_SUFFIX_SHA256`). **Exact match.**

---

## 7. Final Decision

All mandatory hard-reject gates pass with zero defects and strong oracle/baseline separation. Approved immediately as **`ready_for_luna`** (`score = 96`).
