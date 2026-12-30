# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-206-neurips-brainpro-process-condition`

**Verdict**: `ready_for_luna`  
**Audit Score**: **97 / 100**  
**Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper & Official Repository Grounding
- **Paper Verification**:
  - `seed_spec.json`: `pub_year = 2026` (NeurIPS 2026; arXiv:2509.22050v4, 19 Nov 2026).
  - `paper.txt`: present on disk via symlink, `139,818` bytes (`>= 14,000` chars threshold met).
  - `paper.pdf`: present on disk via symlink, verified `PDF document, version 1.7` (43 pages).
  - `PROVENANCE.md`: maps Paper Sections §§1–4, Equations (1)–(12), Algorithm 1, and Appendices A–S directly to concrete upstream files and line ranges (`script/models/BrainPro/BrainPro.py`, `script/channels.py`, `script/pretraining_data.py`, `script/engine_pretraining.py`, etc.) and documents the exact trim audit.
- **Official Repository & Critical-Path Integration**:
  - `upstream-repo/` exists with verified `git rev-parse HEAD` = `776d73efa7718c2bd6675581dbcbb7f04870596d` (exact match to `seed_spec.json` and `PROVENANCE.md`).
  - Substantive upstream code is embedded verbatim (with documented minimal trims) and executed on the critical path:
    - `environment/spatial.py`: embeds `SpatialLearner` (`BrainPro.py:152–224`) including `coarse_grade_spatial_learning`, `fine_grade_spatial_learning`, `GELU` + `GroupNorm(4, 8)`, and `forward`, frozen through `# Extension point` via SHA-256 (`2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7`).
    - `environment/channels.py`: embeds `predefined_channels`, `parse_channel_number`, `build_channel_metadata`, `group_channels_by_name_and_parity`, `align_eeg`, and `channel_mask` (`script/channels.py`), frozen via SHA-256 (`fa1ab2b31d6fda4496e733632e91290d063cdc6c72f2ddad4816c6205f98d4d2`).
    - `environment/window.py`: embeds `MaskedWindow` (`patchify_on_eeg`, `unpatchify_on_eeg`, `apply_maks` from `BrainPro.py:340–371`) and `brain_region_aware_reconstruction_loss` (`BrainPro.py:581–591`), frozen via SHA-256 (`3b72dc67b3a3fd857bc3f15f296d755b98c4ccb8b046ba116d6df03f3caa07ca`).
  - Anti-bypass verified: Role B's `ctrl2_standalone_bypass` receives `reward = 0.0` (6/36 pass; fails live model coupling and all adjoint checks).

---

## 2. Day-1 Anonymity & Hygiene Check
- Full case-insensitive regex sweep across `tasks/bme-206-neurips-brainpro-process-condition/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **ZERO** occurrences of:
  - Paper title, `BrainPro`, author names, `NeurIPS`, arXiv/bioRxiv IDs, DOIs, or GitHub/GitLab URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE-CBCR` preserves the required upstream non-commercial copyright notice verbatim without leaking paper title, authors, venue, or repository URL.
- `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and contains **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Runtime Gate
- **Authentic BME Computation**: Solves a genuine multi-montage 10-10 scalp EEG masked-packet spatial-temporal inverse problem anchored in PyTorch's coarse-to-fine `SpatialLearner` operator:
  - Recovers 8 latent neural modes (4 shared + 4 protocol-selected across affective/motor/residual cues) governed by nonstationary narrowband AR(2) dynamics (`T = 2000`, 200 Hz, 100 ms packets, ~50% spatially/temporally varying packet loss).
  - Jointly handles unknown common-mode reference pickup (colored drift + ocular blinks + 50/60 Hz mains), constrained zero-sum affine per-lead gain drift `g[c,j] = 1 + u[c] + v[c]*tau[j]`, unflagged packet-level electrode contact faults (decaying pops, attenuation, inter-lead bridging + excess broadband noise), and heteroscedastic Gaussian readout noise.
  - Evaluates region-weighted combined MSE, separate shared/selected scalp projections, temporal increment fidelity, and nonlinear GroupNorm+GELU `SpatialLearner.forward` feature fidelity.
- **Container & Resource Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, preserves default `root` user, pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), sets `CUDA_VISIBLE_DEVICES=""`, and runs 100% offline deterministically.
  - Peak RSS measured in Harbor `oracle` = `548.30 MiB` (`<= 3072 MiB` / 3 GiB limit).
  - Total verify wall time = `42.863 s` (`candidate_sec = 34.951 s`), giving `14.0×` headroom inside the 600 s verifier timeout (580 s internal `timeout -k 10` guard).
- **Solution Cleanliness**: `solution/solve.sh` + `solution/inverse.inc` (87 lines) patches only below `# Extension point` in `/workspace/spatial.py` using pure NumPy/SciPy numerical linear algebra. Zero access to `/tests/`, zero hardcoding, zero external I/O.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit
- **No Recipe Leakage / Non-Triviality**: `environment/CONTRACT.md` specifies only the forward physics, calibration linear-operator definition, API contract, units, and exact evaluation metrics—without disclosing solver structure (banded precision RTS, Schur-complement gain updates, line-suppressed fault init, or IRLS schedule). The coupled non-convex estimation problem cannot be self-fuzzed or solved by a single convex KKT step.
- **Independent Solvability**: Role B's blind independent solver (`ctrl0_blind_ref`, written solely from `CONTRACT.md`) passed `36/36` (`reward = 1.0`).
- **Wrong-Control Discrimination** (verified from post-freeze `b-controls/logs_ctrl*` timestamps `16:45–16:47`, strictly after `hidden_gen.py` freeze at `16:44:50`):
  - `ctrl1_nop`: `reward = 0.0` (`2/36` pass).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`6/36` pass).
  - `ctrl3_decoupled_no_gain_no_fault`: `reward = 0.0` (`14/36` pass; fails all 5 axes across all 12 regimes).
  - `ctrl4_strong_static_gain` (competent baseline with exact adjoint + fault rejection + static gain + exact AR(2) RTS, omitting affine drift `v[c]`): `reward = 0.0` (`15/36` pass; Combined pooled `2.898 > 1.38`, Shared `2.156 > 1.11`, Selected `2.178 > 1.19`, Increment `0.881 > 0.86`, Features `0.198 > 0.099`).
  - `ctrl5_strong_no_rts` (competent baseline with exact adjoint + affine gain + fault rejection + per-sample ridge WLS, omitting AR(2) RTS): `reward = 0.0` (`14/36` pass; fails all 5 axes across all 12 regimes).

---

## 5. Native Harbor 0.28.0 Receipts Verification
Inspected Role B's actual Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Task Freeze Integrity**: Latest task file mtime (`tests/hidden_gen.py` at `2026-12-30 16:44:50 +08:00` = `08:44:50Z`) strictly precedes both Harbor trials (`08:48:05Z` and `08:49:13Z`), and both trials share identical `task_checksum = 3ab67285712a79c306929e964667246d89b2d05989d735e4fd82317d76c084a8`.
- **Oracle Trial (`bme-206-neurips-brainpro-process__WnRhKSN`)**:
  - `verifier/reward.txt` = `1.0`, `result.json` -> `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `36/36` passed across all 7 families (432 windows across 12 regimes), `total_verify_sec = 42.863 s`, `peak_rss_mib = 548.30 MiB`.
  - **Oracle Continuous Headroom (`>= 15%` required on all axes)**:
    - Combined: pooled `1.1578 / 1.38` (**+16.10%**), worst `1.4035 / 1.79` (**+21.59%**)
    - Shared: pooled `0.8501 / 1.11` (**+23.42%**), worst `1.0424 / 1.395` (**+25.28%**)
    - Selected: pooled `0.8950 / 1.19` (**+24.79%**), worst `1.0516 / 1.395` (**+24.61%**)
    - Increment: pooled `0.6680 / 0.86` (**+22.33%**), worst `0.7031 / 0.98` (**+28.26%**)
    - Features: pooled `0.0788 / 0.099` (**+20.44%**), worst `0.0888 / 0.129` (**+31.17%**)
- **Nop Trial (`bme-206-neurips-brainpro-process__sM6xpLB`)**:
  - `verifier/reward.txt` = `0.0`, `result.json` -> `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `2/36` passed, `34/36` failed cleanly on `NotImplementedError`.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Linear Adjoint Basis Check (`basis_hook_fields` in `tests/hidden_gen.py` vs `CONTRACT.md` §Calibration)**: Confirmed PyTorch `register_forward_pre_hook` captures exact pre-activation fine + coarse 8-vectors on each electrode basis vector `e_c` (batch=1, feature=1, time=1), summing them and excluding midline `region_idx == 0` from coarse region means over the retained montage. Exact 1:1 match to `CONTRACT.md` (`tol = 1e-10`; oracle achieves `<= 3.55e-15`).
2. **Scoring Reductions & Ceilings (`score_window` & `run_sla_benchmark` in `tests/run_verifier.py` vs `CONTRACT.md` §Acceptance)**: Confirmed all 5 per-window squared losses (region-weighted Combined with `0.5 + sigmoid(8*(m-0.5))` divided by `C*T`, unweighted Shared/Selected, cross-frame-boundary Increment with `T-1` diffs, and `/100` scaled `SpatialLearner.forward` Features normalized separately), 12×36 RMSE aggregation, shared worst-regime branch ceiling (`1.395` checked individually for both Shared and Selected), and unrounded float64 `<=` comparisons match `CONTRACT.md` verbatim.
3. **Boundary Visibility & Exact Received Zero Handling (`boundary_visibility_and_exact_zeros` in `tests/run_verifier.py` vs `CONTRACT.md` §Recording)**: Confirmed tests non-2000 length (`T=400`, consistent with `P=T/20` and `smoke.py` `T=80`), sparse frame visibility (4 leads in frame 5), and received exact `0.0` samples (`vis[:3, 10] = True`, `eeg[:3, 200:220] = 0.0`) checking only contract validity/finiteness/1000 µV amplitude cap—100% fair and consistent with `CONTRACT.md`.

---

## 7. Final Determination
All hard gates (2025–2026 paper/repo grounding, Day-1 anonymity, real-BME-systems authenticity, fairness/headroom, competent-baseline discrimination, and native Harbor 0.28.0 `oracle=1.0`/`nop=0.0` receipts) pass with **0 defects** and **97 / 100** quality score. Approved as **`ready_for_luna`**.
