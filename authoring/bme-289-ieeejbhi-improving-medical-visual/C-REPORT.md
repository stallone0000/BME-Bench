# Role C · Round 1 · Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-289-ieeejbhi-improving-medical-visual` (`T03_MIC`, stack `imaging-gpu`, CPU-only execution on `bmebench-base-imaging-gpu:arm64`)
- **Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100** (0 defects)
- **Harbor 0.28.0 Verified Receipts**: `oracle = 1.0` (`51/51` pass, `0` exceptions), `nop = 0.0` (`4/11` pass, `0` exceptions)
- **Real-Systems Authentic**: `true`
- **Anonymity Clean**: `true`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `pub_year = 2025`, IEEE JBHI, DOI `10.1109/jbhi.2025.3624382` | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists on disk, **73,894 bytes** | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists on disk, valid PDF v1.7, **12 pages** (`pdfinfo` verified) | PASS |
| Concrete `PROVENANCE.md` mapping | Maps Paper Sections III.A–F, IV.A–E, V (Figs. 3–5), VI and Eqs. (1)–(12) directly to upstream repo files (`models/backbones/encoder.py`, `models/place/place_module.py`, `models/triplet_align/img_disease_encoder.py`, `datasets/utils.py`, `datasets/pretrain_dataset.py`, `train_place.sh`) | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `11c165128f81e630eeab834a2d856f283eb9d374`, matching `seed_spec.json` verbatim | PASS |
| Substantive source integration on critical path | `environment/encoder.py` retains verbatim `clones` & `MultiHeadedAttention` from `upstream-repo/place/models/triplet_align/img_disease_encoder.py`; `environment/alignment.py` retains verbatim non-HOG `cal_cov_tool` from `upstream-repo/place/datasets/utils.py` and `attend` (temperature `0.1`) from `cal_disease_loss` in `upstream-repo/place/models/place/place_module.py`. Both prefixes are SHA-256 locked (`2631` bytes & `1467` bytes) and `c2_standalone_bypass` fails immediately (`0/1`, `reward = 0.0`). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Full-task grep audit** across `tasks/bme-289-ieeejbhi-improving-medical-visual/**` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **Zero** paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, dataset names (`MIMIC-CXR`, `CheXpert`, `SIIM`, `RSNA`, `COVIDx`), or GitHub/GitLab URLs.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Public surface SHA-256 digests for all 7 files (`environment/CONTRACT.md`, `Dockerfile`, `alignment.py`, `encoder.py`, `smoke.py`, `instruction.md`, `task.toml`) match `PUBLIC-HANDOFF.md` verbatim.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
  - No `[verifier.environment]` block present.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**:
  - Executes genuine upstream PyTorch visual-language grounding readers (`MultiHeadedAttention` spatial cross-attention, `attend` sentence-to-visual alignment with no-support slot, and `cal_cov_tool` 8×8 inter-patch covariance readout) coupled to a physics-based chest subtraction projection phantom.
  - Models log-attenuation elliptical Gaussian lung opacities (`64×64` detector, 4 mm pitch), smooth lung-distinct geometric warp, oblique-stage depth-correlated parallax, local Jacobian shear/magnification, position-dependent attenuation response, packet-level mixed temporal subtraction (`I = g sum_j T_j + b sum_j R_j + N` with `g in [0.7, 1.3]`, `|b| in [0.35, 0.9]`, `4–8 px` stage translation + boundary saturation), curved residual ribs, mediastinal/diaphragmatic soft tissue, medical devices, unreported opacity distractors, correlated noise, and unit slot-capacity conservation.
  - Not a synthetic stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets deterministic 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`), requires no GPU (`gpus = 0`), and runs 100% offline.
  - Peak combined memory (`verifier VmHWM + worker VmHWM`) = `1050.66 + 793.10 = 1843.77 MiB <= 3072 MiB` (well within `<= 3 GiB`).
  - Replay determinism: exact `0.0` max-abs-diff on `cov`, `M`, `F`, `p` when replaying site 0 after all 18 sites in the same interpreter (`<= 1e-5` contract limit).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut & Clean Oracle (`solution/solve.sh`)**:
  - `CONTRACT.md` defines the physics, coordinate conventions, fixed readouts, invariants, and metrics without leaking closed-form solver recipes.
  - `solution/solve.sh` implements clean IRLS site calibration (Hungarian peak assignment + residual Gauss-Newton refinement), FFT translation profiling + linear `(g, b)` estimation, local DCT nuisance projection + joint 12-parameter damped Gauss-Newton `T/R` separation, and exact quadratic log-Gaussian query/key encoding. It never reads `/tests/` or alters immutable prefixes (`sed -i '/^# === extension ===/q'`).
- **Wrong-Control Discrimination (verified directly from `b-controls/results/*/results.json`)**:
  - `c1_nop`: `reward = 0.0` (`4/11` pass)
  - `c2_standalone_bypass`: `reward = 0.0` (`0/1` pass — immutable prefix violation caught before worker spawn)
  - `c3_decoupled_static`: `reward = 0.0` (`11/51` pass, fails all 6 regimes + pooled)
  - `c4_strong_competent_baseline`: `reward = 0.0` (`33/51` pass — passes Covariance `0.2118` and False `0.0834`, fails Miss/Field/Spatial/Contrast across all 6 regimes + pooled)
  - `c5_r0_winner_replay` (Round 0 `gpt-6.2-sol medium` trial `HwTcLR4`): `reward = 0.0` (`9/51` pass, fails all 6 metrics across all 6 regimes + pooled)
  - `c6_role_a_strong_baseline`: `reward = 0.0` (`39/51` pass — passes Covariance/Field/Spatial/Contrast, fails Miss `0.1694` and False `0.3027` across all 6 regimes + pooled)

---

## 5. Role B Native Harbor 0.28.0 Receipts Verification

Verified directly against on-disk Harbor 0.28.0 artifacts (both completed at `18:44:45` and `18:45:06 +0800`, strictly after the latest task file modification at `18:43:14 +0800`):

- **Oracle (`bme-289-ieeejbhi-improving-medic__ktJqmap`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `51/51` pass across all 9 families (`integrity_and_isolation` 3/3, 6 regimes × 6 = 36/36, `replay_and_resources` 6/6, `pooled_sla_limits` 6/6), `runtime_sec = 46.512 s` (`12.4×` margin vs `575 s` inner / `12.9×` vs `600 s` outer), `memory_mib.total = 1843.77 MiB`, `max_slot_load = 0.999990`, `replay_max_abs_diff = 0.0`.
- **Nop (`bme-289-ieeejbhi-improving-medic__fFfbsE8`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `4/11` pass (`7` fail cleanly on `NotImplementedError: complete the report branch`), `runtime_sec = 1.357 s`.

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Max-Regime Oracle | Max-Regime Limit | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Covariance | 0.215121 | 0.274 | +21.5% | 0.221619 | 0.284 | +22.0% |
| Miss | 0.090187 | 0.126 | +28.4% | 0.116306 | 0.160 | +27.3% |
| False | 0.101011 | 0.193 | +47.7% | 0.169015 | 0.267 | +36.7% |
| Field | 0.258533 | 0.355 | +27.2% | 0.326475 | 0.424 | +23.0% |
| Spatial | 0.100539 | 0.137 | +26.6% | 0.125151 | 0.170 | +26.4% |
| Contrast | 0.218016 | 0.295 | +26.1% | 0.270947 | 0.368 | +26.4% |

All 12 continuous metrics comfortably exceed the `>= 15%` fair oracle headroom bar (`+21.5%` to `+47.7%`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Float32 Slot Capacity & Unlimited No-Support Slot (`verifier.py:130-137` vs `CONTRACT.md:57,65`)**:
   - `verifier.py` evaluates `W = F.softmax(torch.bmm(words_t, visual_t.permute(0, 2, 1)) / 0.1, dim=-1)` in `float32` and enforces `W[:, :, :4].sum(dim=1).max() <= 1.0001`, exempting slot 4 (no-support) exactly as specified.
2. **Readout Bounds, `|p - sum(M)|` Invariant, and Float64 Metric Definitions (`verifier.py:146-163, 240-275` vs `CONTRACT.md:61-81`)**:
   - `mass in [0, 30]`, `proxy in [0, 0.8]`, `F in [0, 0.35]`, `p = pooled[..., 5] in [0, 1.00001]` (constant-one plane at index 5 of `alignment.py:49`), and `|p - sum(M)| <= 1e-5` match `CONTRACT.md` verbatim.
   - All 6 metric formulas (`Covariance`, `Miss`, `False`, `Field`, `Spatial`, `Contrast` with `d = max(sum(M), 1e-12)` and float64 reductions) and all 12 inclusive thresholds (`<=`) match `CONTRACT.md` to exact precision.
3. **Packet Causality, Isolation & Phantom Physics Ranges (`verifier.py:322-436`, `phantom.py` vs `CONTRACT.md:10-45`)**:
   - `forecast` executes and is validated before paired packets are sent; packets `0..3` execute strictly sequentially; `worker.py` passes fresh C-contiguous `float32` copies of `cal_images`/`cal_reports`; `phantom.py` respects all stated physical ranges (`g in [0.7, 1.3]`, `|b| in [0.35, 0.9]`, `shift in [4, 8] px`, `2–4` current rows, `ro_clean <= 0.78 <= 0.8`, `T` mass `<= 27.5 <= 30`, `T` max `<= 0.32 <= 0.35`, both `S` and `U` nonempty).

---

## 7. Final Decision

Zero real defects found across grounding, anonymity, real-systems authenticity, fairness, discrimination, and Harbor 0.28.0 receipts. **Approved: `ready_for_luna` (score `96`).**
