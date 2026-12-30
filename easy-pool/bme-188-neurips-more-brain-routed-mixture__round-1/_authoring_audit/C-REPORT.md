# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-188-neurips-more-brain-routed-mixture` (Round 1)

**Verdict:** `ready_for_luna`  
**Audit Score:** **96 / 100**  
**Real Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Gate | Status | Evidence |
|---|---|---|
| Publication year (`2025` or `2026`) | **PASS** | `seed_spec.json`: `pub_year = 2025` (NeurIPS 2025, *"MoRE-Brain: Routed Mixture of Experts for Interpretable and Generalizable Cross-Subject fMRI Visual Decoding"*). |
| Local `paper.pdf` valid | **PASS** | `file -L authoring/.../paper.pdf` confirms `PDF document, version 1.7, 15 page(s)` with `%PDF-` header. |
| Local `paper.txt` >= 14,000 chars | **PASS** | `89,918` bytes (`2,052` lines), well above the 14,000-char minimum. |
| `PROVENANCE.md` mapping | **PASS** | Maps concrete Paper Sections/Figures/Equations (§§2.1–2.4, §§3.1–3.5, Appendices A–K, Figs. 2a–b, Eqs. 1–11) to upstream repo files (`routers.py`, `brain_moe_encoder.py`, `base_encoders.py`, `nbs/viz_prf.py`) and documents Round 1 scope boundaries. |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` verified as `53bc5dbad9313717320452b6b6d0e43656e4f903`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive source integration on critical path | **PASS** | Verified direct symbol/architecture integration between `upstream-repo/{brain_moe_encoder.py, routers.py, base_encoders.py, nbs/viz_prf.py}` and `environment/{brain_moe_encoder.py, routers.py, base_encoders.py, prf.py}` (`BrainMoEMulti`, `ExpertRouter`, `DiffuseRouter`, `DiffuseTimeRouterAttn`, `DiffuseSpaceRouterCrossAttn`, `RidgeRegression`, `BrainNetwork`, `create_prf_matrix`). Standalone bypass fails `0.0` (`8/63` checks, 14 failed families including `component_anti_bypass_symmetry`). |

---

## 2. Day-1 Anonymity, Hygiene & Zero Provenance Leak Check

| Check | Status | Evidence |
|---|---|---|
| Agent-visible provenance leaks (`instruction.md`, `environment/**`, `task.toml`) | **PASS** | Case-insensitive regex scan for paper title (`MoRE-Brain`/`more-brain`), authors, `NeurIPS`, `2505.15946`, `arXiv`, `bioRxiv`, `GitHub`/`GitLab`, `DOI`, and `bme-188`/`bme188` returned **0 matches**. No task-root `README.md` exists. (The third-party 2023 MIT notice in `environment/base_encoders.py` attributes the upstream residual mixer dependency without revealing the 2025 seed paper/authors/venue/repo.) |
| Local/infra/mirror leaks across entire `tasks/bme-188-neurips-more-brain-routed-mixture/` | **PASS** | Scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**. |
| `task.toml` compliance | **PASS** | `author_name = "BME-Bench"`, `category = "T07_NRE"`, no `[verifier.environment]`, CPU-only (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`). |
| Public handoff hash integrity & clean tree | **PASS** | All 9 public files (`instruction.md`, `task.toml`, `environment/*`) match `PUBLIC-HANDOFF.md` SHA-256 digests (`9/9 OK`). Zero symlinks, `__pycache__`, or `.pyc` files under `tasks/`. `tests/test.sh` is executable (`-rwxr-xr-x`). |

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Solves a coupled nonlinear cross-subject visual fMRI inverse problem grounded directly in the upstream MoRE-Brain hierarchy and retinotopic pRF model:
  - Retinotopic 2D Gaussian pRF calibration (`W[384,2]`, unit-sum over the 8×8 visual grid via `prf.create_prf_matrix`) across 25 candidate fixation gazes (`M[25,384,128]`).
  - Event-driven divisive contrast adaptation recurrence (`S[e+1,v]`, saturation constant `0.64`, per-voxel `strength[v]`, inter-event `retain[e]`) convolved with 3-class heterogeneous double-gamma HRFs (`h[3,T,E]`).
  - Simultaneous multi-slice paired-plane readout mixing (`p(v) = (v + V/2) mod V`) with latent binary navigator segment labels (`u[segment[t]]`).
  - Spatiotemporal noise with AR(1) temporal correlation across censored volume gaps (`rho <= 0.7`) plus low-rank shared physiological spatial modes (`modes[V,L]`), unmarked intermittent slab readout faults (`< 10%` rate, `1–2 pp` std), nuisance regression (`z[T,6]`), and discrete eye-tracker origin registration (`O[3,2]`).
  - Frozen four-level hierarchical MoE decoder conditioning (`BrainMoEMulti.condition` via `RidgeRegression`, `BrainNetwork`, `ExpertRouter`, and `DiffuseRouter`).
- **Container, Offline & Resource Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, stores clean frozen copies in `/opt/frozen/`, runs 100% offline deterministically, and stays well within the `<= 3 GiB` (`3072 MiB`) total memory ceiling (`1281.72 MiB` combined verifier + worker peak RSS).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut & Non-Triviality**: Joint nonlinear + discrete inverse problem (latent binary navigator intervals, discrete epoch gaze origins, unmarked slab faults, divisive adaptation feedback); neither self-fuzzable nor reducible to convex KKT certification. `CONTRACT.md` specifies exact forward equations, coordinate conventions, and limits without leaking closed-form solver recipes.
- **100% Fairness & Headroom**: Every hard invariant, unit/coordinate convention, metric formula, component sign-symmetry test, determinism tolerance (`1e-12`), and inclusive unrounded SLA limit is explicitly stated in `instruction.md` + `environment/CONTRACT.md`. Oracle achieves **+19.94% to +29.14% pooled headroom** and **+22.71% to +35.19% worst-regime headroom** across all 6 continuous metrics (all `>= 15%`), in `84.362 s` (`7.11×` below `600 s`), with zero flaky microbenchmarks.
- **No Cheating in `solution/`**: Inspected `solution/solve.sh` and `solution/adapter.py`; uses only documented NumPy/SciPy operations and `/workspace/prf.py`, with zero references to `/tests/`, `/opt/frozen/`, or `/logs/verifier/`.
- **Verified Wrong-Control & Round-0 Winner Failure (`b-controls/r1_logs/`)**:
  - `nop` (Harbor): `0.0` (`6/63`, 16 failed families).
  - `r1_ctrl2_standalone_bypass`: `0.0` (`8/63`, 14 failed families; fails `component_anti_bypass_symmetry`).
  - `r1_ctrl3_decoupled_naive`: `0.0` (`21/63`, 13 failed families).
  - `r1_ctrl4_r0_winner_linear` (archived Round-0 winning linear GLS + AR(1) + modes + faults + `cov^-1` + `O` solver, verified against `HARBOR-SOL62M-R0.json`): `0.0` (`36/63`, 13 failed families — fails all 12 regimes + pooled SLA; pooled `W=0.4807`, `X=0.4651`, `S=0.5052`, `C=0.4266`).
  - Four strong single-mechanism ablations (`r1_ctrl5a_strong_static_adpt`, `r1_ctrl5b_strong_avg_leak`, `r1_ctrl5c_strong_no_faults`, `r1_ctrl5d_strong_no_modes`): all `0.0` (`34–44/63`, each failing all 12 regimes + pooled = 13 failed families).

---

## 5. Verified Native Harbor 0.28.0 Receipts (Role B)

Verified directly on disk under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (both finished at `15:38:47`–`15:40:35`, after the latest task file modifications at `15:38:00`):

| Run | Trial ID | `reward.txt` | `exception_info` | `results.json` Counts | Families | Runtime | Combined Peak RSS |
|---|---|---:|---|---:|---:|---:|---:|
| **Oracle** | `bme-188-neurips-more-brain-route__G4EUQJq` | `1.0` | `null` | `63 / 63` pass | `19` (`0` fail) | `84.362 s` | `1281.72 MiB` (`643.71 + 638.01`) |
| **Nop** | `bme-188-neurips-more-brain-route__Qs4XRHc` | `0.0` | `null` | `6 / 63` pass (`57` fail) | `19` (`16` fail) | `4.579 s` | `1112.85 MiB` (`599.90 + 512.95`) |

Oracle pooled / worst-regime metrics confirmed from `verifier/results.json`:
- `W`: pooled `0.031064 <= 0.0390` (+20.35%), worst `0.036096 <= 0.0467` (+22.71%)
- `X`: pooled `0.166170 <= 0.2240` (+25.82%), worst `0.173043 <= 0.2590` (+33.19%)
- `diff`: pooled `0.312227 <= 0.3900` (+19.94%), worst `0.324742 <= 0.4350` (+25.35%)
- `S`: pooled `0.054562 <= 0.0770` (+29.14%), worst `0.057562 <= 0.0870` (+33.84%)
- `D`: pooled `0.056889 <= 0.0745` (+23.64%), worst `0.062929 <= 0.0915` (+31.22%)
- `C`: pooled `0.113749 <= 0.1590` (+28.46%), worst `0.119907 <= 0.1850` (+35.19%)

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

Executed 5 targeted numerical & invariant spot-checks directly on `tests/phantoms_hidden.py` against `environment/prf.py` and `environment/CONTRACT.md` inside `bmebench-base-neuro-signal:arm64` (`--network none`):

1. **pRF Map Definition (`exact_maps` vs `prf.create_prf_matrix`)**: Max abs diff `1.83e-15` (`< 1e-14`), confirming exact agreement on 8×8 grid `[-3.5, 3.5]`, row-0 = smallest `y`, unit-sum normalization over 64 points, and channel scaling by `W[v, c]`.
2. **All 36 Scored Subjects Invariants, Adaptation & Paired-Plane Mixing**: Verified `rho in [0, 0.7]`, `fault_rate < 0.10`, `fault_std in [1, 2]`, `|W[v]| in [0.6, 1.4]`, `|X|, |known| < 7.0`, `O[0] == 0`, distinct `options` rows, `retain in (0, 1)`, `strength > 0`, `leak in [0, 0.5)`, zeroed censored `y`, exact `S[0] == 0` and manual recurrence check at `e=0 -> 1` (`< 1e-15`), and exact paired-plane sum conservation `(A[:, :192] + A[:, 192:]) == (D[:, :192] + D[:, 192:])` (`< 1e-13`).
3. **Spatial Differences Edge Layout (`spatial_differences`)**: Verified exact `2 * (8*7 + 7*8) = 224` edges per field with right-minus-left (`+1`) and upper-minus-lower (`+8`) indexing matching `64*c + 8*row + col`.
4. **SLA Limits**: Verified `POOLED_LIMITS` and `REGIME_LIMITS` in `tests/phantoms_hidden.py` match `environment/CONTRACT.md` identically on all 12 entries.
5. **Component Anti-Bypass Fixture**: Verified `make_component_subject()` generates `W_arb` of shape `(384, 2)`, `float64`, strictly in `[-1.2, 1.2]`.

---

## 7. Final Decision

All mandatory iron-law, anonymity, real-systems authenticity, fairness, anti-shortcut, baseline-discrimination, and native Harbor 0.28.0 receipt gates pass cleanly with **0 defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
