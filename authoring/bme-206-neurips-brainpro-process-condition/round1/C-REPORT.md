# Role C Independent Engineering, Real-Systems & Anonymity Audit Report — `bme-206-neurips-brainpro-process-condition` (Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: **97 / 100**  
**Defects**: None (0)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Requirement | Observed Evidence | Status |
| --- | --- | --- | :---: |
| Publication year | `pub_year in (2025, 2026)` | `2026` (NeurIPS 2026, arXiv:2509.22050v4) in `seed_spec.json` | PASS |
| Full-text paper PDF | Valid PDF on disk | `paper.pdf` → valid PDF v1.7, `4,396,283` bytes (43 pages) | PASS |
| Full-text paper TXT | `>= 14,000` chars on disk | `paper.txt` → `139,818` bytes (~10× threshold) | PASS |
| `PROVENANCE.md` mapping | Concrete Paper Sections/Equations → Repo Files | Detailed Reading Map linking §§1–4, Alg. 1, Eqs. (1–18), Apps. A–S to exact line ranges in `script/models/BrainPro/BrainPro.py` (`152–224`, `340–388`, `581–611`), `script/channels.py`, `script/pretraining_data.py`, `script/engine_pretraining.py`, plus Trim Audit | PASS |
| Upstream repo & `head_sha` | Repo exists with exact pinned SHA | `upstream-repo/` HEAD `776d73efa7718c2bd6675581dbcbb7f04870596d` matches `seed_spec.json` & `PROVENANCE.md` | PASS |
| Substantive code integration | Upstream source code on critical execution path | `environment/spatial.py` embeds upstream `SpatialLearner` (`M:152–224`); `environment/channels.py` embeds 60-lead 10-10 montage, parity grouping, `align_eeg`, `channel_mask`; `environment/window.py` embeds `MaskedWindow` (`M:340–371`) & `brain_region_aware_reconstruction_loss` (`M:581–591`). Grader directly hooks `SpatialLearner.forward` for calibration and evaluates `SpatialLearner.forward` for `features` loss; `standalone_bypass` fails `0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Regex scan across entire `tasks/bme-206-neurips-brainpro-process-condition/`**:
  - Paper title (`BrainPro`), all 9 author names, venue (`NeurIPS`), arXiv/bioRxiv IDs (`2509.22050`), DOI/GitHub/GitLab URLs: **0 matches**.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`): **0 matches**.
  - No task-root `README.md` exists.
  - `environment/LICENSE-CBCR` preserves the required upstream CBCR License 1.0 copyright text verbatim without leaking paper title, authors, venue, DOI, arXiv ID, or repository URL.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`.
  - No `[verifier.environment]` block present.
- **Public handoff SHA-256 verification**: All 9 public files (`instruction.md`, `task.toml`, `environment/*`) match `PUBLIC-HANDOFF.md` byte-for-byte, and `spatial.py` frozen prefix (`3159` bytes through `    # Extension point\n`) matches `2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Gate

- **Authentic Biomedical Engineering Computation**:
  - Genuine neuro-signal masked multi-montage EEG spatial-temporal inverse reconstruction on the 60-lead 10-10 montage / 24 hemispheric regions with paired shared + protocol-conditioned (`affective`/`motor`/`residual`) coarse-and-fine spatial filter banks.
  - Causal 100 ms (20-sample @ 200 Hz) frame-by-frame streaming recovery with zero lookahead, continuous 50 Hz + 80 Hz calibrated test excitation, per-lead drifting gains & fractional delays `d in [0, 2]`, wandering baselines, unannounced montage resynchronizations, colored common-reference drift + blink excursions, persistent asymmetric packet erasures, and up to 20% unflagged contact faults (transients, attenuation, electrode bridging + excess noise).
  - Neither a stdin/stdout JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Runtime Rules**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU env vars (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`), and runs 100% offline deterministically.
  - Peak RSS: `540.77 MiB` (`<= 3072 MiB` / `<= 3 GiB` limit).
- **Oracle Integrity (`solution/solve.sh`, `solution/inverse.inc`)**:
  - Cleanly installs `SpatialLearner.adjoint` and `SpatialLearner.recover` below `# Extension point` without touching frozen lines or reading `/tests/`.
  - Implements genuine causal inference (exact fine+coarse adjoint, high-frequency DCT pilot transfer estimation with resynchronization jump detection, joint `(Z, r, b)` delayed observation normal equations, IRLS fault downweighting, and trailing Cholesky Schur-complement covariance propagation).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-Triviality & Zero Recipe Leakage**:
  - `CONTRACT.md` specifies the complete forward acquisition physics, interface contract, boundary conditions (`t = -2, -1`), and all 6 loss metrics + ceilings without leaking any closed-form inverse recipe.
  - Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem.
- **Discrimination Controls Verification** (verified from `b-controls/out_*/{reward.txt,results.json}` and Harbor `nop`):
  1. `nop` (Harbor): **0.0** (`6/12` checks, `NotImplementedError` on `calibration_adjoint`).
  2. `ctrl2_standalone_bypass`: **0.0** (`6/12` checks, fails `calibration_adjoint` 0/6).
  3. `ctrl3_decoupled_per_frame`: **0.0** (`16/40` checks, 199/336 sessions early-stop LB, fails all 12 regimes & all 6 axes).
  4. `ctrl4_strong_competent_baseline`: **0.0** (`20/40` checks, runs all 336/336 sessions cleanly; genuinely bug-free full MAP smoother with exact adjoint, noise-subspace fault pre-screen + IRLS, EM pilot `(g, d)` + resync tracking, exact fractional delay, AR(2) + adaptive blink variance, dropping only dense cross-frame `b–Z–r` off-diagonal covariance — passes `increment` and `seam`, fails all 12 regimes & 4/6 axes: `combined`, `shared`, `selected`, `features`).
  5. `ctrl5_round0_adapted`: **0.0** (`16/40` checks, 200/336 sessions early-stop LB; archived Round 0 winning strategy fails all 12 regimes & all 6 axes).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

File modification timestamps confirm zero modifications to `tasks/bme-206-neurips-brainpro-process-condition/` after Harbor execution (`tests/grade.py` mtime `18:04:07`; Harbor oracle ran `18:04:14–18:06:11`; Harbor nop ran `18:06:21–18:06:40`).

| Harbor Job | `reward.txt` | `exception_info` | Checks | Sessions | Elapsed (s) | Peak RSS (MiB) |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `bme-206-neurips-brainpro-process-condition-oracle` | **1.0** | `null` (`0` errors) | **40 / 40** | **336 / 336** (`early_stopped_any=false`) | 96.859 s (6.19× margin) | 540.77 |
| `bme-206-neurips-brainpro-process-condition-nop` | **0.0** | `null` (`0` errors) | 6 / 12 | 0 / 336 | 0.033 s | 504.94 |

### Verified Oracle Headroom Across All 12 Continuous SLA Axes

| Axis | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst-Regime | Regime Ceiling | Worst-Regime Headroom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined (µV) | 2.2412 | 2.680 | **16.37%** | 2.5008 | 3.190 | **21.60%** |
| Shared (µV) | 1.0868 | 1.360 | **20.08%** | 1.2113 | 1.535 | **21.09%** |
| Selected (µV) | 1.0122 | 1.260 | **19.66%** | 1.1832 | 1.460 | **18.96%** |
| Increment (µV/sample) | 0.8178 | 1.035 | **20.98%** | 0.8779 | 1.105 | **20.55%** |
| Features (dimensionless) | 0.1440 | 0.178 | **19.07%** | 0.1512 | 0.198 | **23.63%** |
| Seam (µV/sample) | 1.8971 | 2.320 | **18.23%** | 2.0664 | 2.490 | **17.01%** |

All 12 continuous axes sit cleanly in **16.37%–23.63%** headroom (`>= 15%` required).

---

## 6. Direct Ground-Truth Spot-Check (`tests/grade.py` vs `environment/CONTRACT.md`)

1. **Spatial Adjoint Basis Verification (`reference_linear_response_via_hooks`)**: Hooks `activation_fine` and `activation_coarse` inputs directly on `torch.eye(C, dtype=torch.float64).view(C, 1, C, 1)` and sums pre-activation tensors, matching `CONTRACT.md` ("sum of the two eight-vectors immediately before their respective activations... maximum absolute error at most 1e-10"). Correctly covers midline `Z` channels (`region_idx == 0`), minimal 1-grouped-lead montage, and `1e3`/`1e-3` rescaled banks.
2. **Fractional Delay & Prehistory Boundary (`t = -2, -1`)**: `U_ext[:, :2] = p_ext[:2]`, `l = min(1, floor(d))`, `f = d - l`, handling `d = 2.0` (`l = 1, f = 1.0`) cleanly without OOB indexing and applying current-frame `(g, d, b)` across all 20 samples including cross-boundary lags, matching `CONTRACT.md` item 3–4 verbatim.
3. **Six Loss Axes, Protocol Weights, Non-Writeable Buffers & Early-Stopping**: Every formula (`w = 0.5 + 1/(1+exp(-8*(m-0.5)))` without weight-sum normalization, 1-second bin averaging before squaring for `Shared`/`Selected`, unscaled `T-1` diffs for `Increment`, `Y/100` through frozen `SpatialLearner.forward` averaged equally over `{X,S,D}` for `Features`, 99 frame-handoff diffs for `Seam`, read-only float64 input arrays + visibility immutability check, and strict all-6-axes lower-bound early stopping) matches `CONTRACT.md` identically.

---

## 7. Final Determination

All hard-reject gates pass with zero defects. Approved as **`ready_for_luna`** with score **97 / 100**.
