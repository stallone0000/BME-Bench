# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-141-ieeetmi-fedlppa-learning-personali`

**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025` or `2026`) | `seed_spec.json`: `pub_year = 2025`, IEEE TMI (`10.1109/tmi.2024.3483221`), arXiv `2402.17502v2` | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists (`78,632` bytes) | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists (`7,017,092` bytes, valid 12-page PDF v1.5 verified via `pdfinfo`) | PASS |
| `PROVENANCE.md` Paper-to-Repo Trace | Maps Sections III-A/B/C/D, IV-A–D, Eqs. 1–17, Figs. 2–5, Alg. 1 to `code_v4/{train.sh, flower_common_v4.py, networks/unet.py, flower_pCE_2D_v4_FedLPPA.py, utils/losses.py, val_2D.py, dataloaders/dataset.py}` | PASS |
| `upstream-repo/` & exact `head_sha` | `git rev-parse HEAD` == `c0d7b9245f8fd83d5f42f69f603356e49d07be3a` (matches `seed_spec.json` & `PROVENANCE.md`); all 7 cited upstream files verified on disk | PASS |
| Critical-path source-code integration | Line-level comparison confirms authentic extraction into `environment/context.py` and `environment/decoder.py`: `ConvBlock` (`unet.py:175–192`), `SpatialAttentionBlock`, `ChannelAttentionBlock` (with inverted channel affinity), `AffinityAttention` (`unet.py:981–1060`), cosine-similarity `broadcast` (`flower_common_v4.py:1489–1561`), `personalize` (`flower_common_v4.py:1590–1635`), and detached dual-head `proposal` (`flower_pCE_2D_v4_FedLPPA.py:264–295`). `tests/verify.py` enforces byte-identical `context.py` SHA-256 (`7b1d896a...`), and Role B's `ctrl2_bypass` fails `0.0` (7/51). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Automated grep scan** across all files in `tasks/bme-141-ieeetmi-fedlppa-learning-personali/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title, method names (`FedLPPA`, `FedUni`, `UNet_UniV5`, `personalized prompt`, `flower`), all author names, venue (`IEEE`, `TMI`), DOI (`10.1109`, `3483221`), arXiv/bioRxiv IDs (`2402.17502`), GitHub/GitLab URLs (`llmir`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches (100% clean)**.
- **`task.toml` hygiene**: `author_name = "BME-Bench"`, `category = "T03_MIC"`, `difficulty = "hard"`, no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Genuine BME Imaging & Federated Personalization**: Combines upstream FedLPPA dual-head spatial/channel affinity features, prompt-similarity broadcast, and bounded per-coefficient personalization with a genuine coupled retinal optic disc/cup polar imaging inverse problem (3×3 spectral mixing of disc/cup/vasculature, Gaussian optical edge PSF $\Phi((T-r)/\sigma)$, peripapillary crescent artifact, sector illumination attenuation, smooth 2D additive fields & correlated texture, coupled 1st/2nd-harmonic scanner registration distortion, glaucomatous cup notches, and hard weak-label/2-px nesting constraints). Not an offline stdin/stdout JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime**: `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, preserves default root user, sets single-threaded deterministic CPU env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NVIDIA_VISIBLE_DEVICES=void`), runs 100% offline deterministically (`gpus = 0`, no GPU compose needed), peak RSS `597.85 MiB` (`<= 3072 MiB` budget), verifier elapsed time `14.49 s` (`41.4x` under `600 s` timeout).
- **`solution/solve.sh`**: Cleanly implements `calibrate` (L-BFGS-B using `personalize`/`proposal`) and `refine` (spectral unmixing, local nuisance-aware Gauss-Newton with crescent & confidence weighting, coupled site/eye/registration basis, spectral high-pass regularization, and exact nested-bound projection) strictly inside `/workspace/decoder.py`. Zero cheating, zero `/tests/` access.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)

- **Not a self-certifiable convex KKT puzzle**: While `calibrate` is a strictly convex box-constrained KKT step, `refine` is the core non-trivial coupled imaging inverse problem. Role B's independent wrong-control matrix (`authoring/.../b-controls/`) confirms:
  - `ctrl1_nop`: `reward = 0.0` (`7/51` checks)
  - `ctrl2_bypass` (standalone bypass): `reward = 0.0` (`7/51` checks)
  - `ctrl3_decoupled_naive` (exact `calibrate` + unmix + radial gradient peak + boxcar + exact projection): `reward = 0.0` (`36/51`, fails 11/12 regimes, 4/5 pooled SLAs)
  - `ctrl4_strong_baseline` (exact `calibrate` + unmix + per-ray erf/linear-bg Gauss-Newton + circular Tikhonov + exact projection): `reward = 0.0` (`36/51`, fails 11/12 regimes, 4/5 pooled SLAs: Disc -49.7%, Cup -20.6%, Tail -36.9%, Rim -69.0%)
  - `blind_ref_solver` (exact `calibrate` + unmix + 2D smooth gain/field/crescent + per-eye coupled disc-cup Gauss-Newton + Charbonnier cup smoothing + exact projection, missing cross-eye site/registration pooling): `reward = 0.0` (`43/51`, fails 5/12 regimes, 3/5 pooled SLAs: Disc -0.65%, Tail -10.1%, Rim -31.3%)
- **No Algorithm Leakage in `CONTRACT.md`**: Specifies exact coordinate conventions, physical forward model, KKT objective, hard geometric constraints, and scoring SLAs without revealing solver design (`motion_basis`, FFT cutoff `[9, 19]`, Huber reweighting, etc.).
- **Fairness & Oracle Headroom**: Every scored metric and invariant is derivable from `instruction.md` + `CONTRACT.md`. Oracle achieves **+22.56% to +36.75%** pooled headroom and **+19.33% to +47.22%** worst-regime headroom across all 5 continuous metrics (well above `>= 15%`), with zero flaky timing microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run)

All files in `tasks/bme-141-ieeetmi-fedlppa-learning-personali/` have modification timestamps strictly earlier (`<= 08:39:19 +08`) than both Harbor runs (`08:42–08:43 +08`).

| Harbor Job | Trial ID | `reward.txt` | `exception_info` | `reward_valid` | Checks Passed | Elapsed | Peak RSS |
|---|---|---:|---|---|---:|---:|---:|
| `bme-141-ieeetmi-fedlppa-learning-personali-oracle` | `bme-141-ieeetmi-fedlppa-learning__rLa3i4K` | `1.0` | `null` | `true` | `51 / 51` | `14.49 s` | `597.85 MiB` |
| `bme-141-ieeetmi-fedlppa-learning-personali-nop` | `bme-141-ieeetmi-fedlppa-learning__RbEckZn` | `0.0` | `null` | `true` | `7 / 51` | `3.81 s` | `575.64 MiB` |

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md` (PASS)

1. **Calibration Objective & KKT Gradient (`tests/verify.py:_calibration_kkt_residual`)**: Verified term-by-term against `CONTRACT.md`: all-one gate teacher `V1`, logit `Z=(V-r)/1.25` with `r=q+0.5`, tie-breaking `0.78*p0 + 0.22*p1 > 0.5` (ties -> `0`), weights `1/L` (observed) and `0.055/M` (unobserved), half-sum BCE (`0.5/1.25 = 0.4` derivative), `0.012*sum((G-0.6)^2)` (`0.024*(G-0.6)`), `0.02*mean((V0-V1)^2)` (`±0.04/M*(V0-V1)`), and `max |W - clip(W - grad, 0, 1)| <= 1e-5`. Exact match.
2. **Hard Geometry & Tight Boundary Feasibility (`tests/verify.py:_check_geometry`, `tests/hidden_gen.py:tight_brackets_and_nesting_floor`)**: Verified `1 <= P <= R-1`, `P_disc >= P_cup + 2.0`, interior `P >= r + 0.05`, exterior `P <= r - 0.05` at `1e-8` tolerance. Hand-checked all tight bracket marks in `tight_brackets_and_nesting_floor` (e.g., `r_cup_in=25.5 -> P_cup>=25.55`, `r_disc_out=28.5 -> P_disc<=28.45`, feasible nesting window `[27.55, 28.45]`; `q=1` cup exterior -> `[1.0, 1.45]`; `q=61` disc interior -> `[61.55, 63.0]`) — strictly feasible.
3. **Analytical Metrics & Inclusive SLA Ceilings (`tests/verify.py:_score_batch`, `LIMITS`)**: Verified analytical sector Dice loss `sum |P^2 - T^2| / sum (P^2 + T^2)`, linear-interpolated 95th percentile at `0.95*(2A-1)`, rim RMS, displacement RMS, and exact match of all 5 pooled and per-regime ceilings.
4. **Auxiliary Invariant Fairness (`F2:local_eq_remote_and_tie_break`, `F3:eye_permutation_equivariance`)**: Verified mathematically that when `local == remote`, KKT `<= 1e-5` automatically implies `|W - 0.60| <= 1e-5 / 0.024 = 4.17e-4 < 1e-3`, and strict convexity (`>= 0.024`) guarantees `|W_a1 - W_p| <= 8.4e-4 < 1e-3`; `eq_d <= 2e-3` fairly enforces eye-order symmetry stated in `CONTRACT.md`.
