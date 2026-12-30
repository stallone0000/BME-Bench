# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-205-medicalimage-temporal-diffusion-br`

**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100`  
**Defects**: `0`  
**Platform**: DGX Spark (`linux/arm64`, Docker + Harbor 0.28.0)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Seed metadata** (`authoring/bme-205-medicalimage-temporal-diffusion-br/seed_spec.json`):
  - `pub_year`: `2026` (`in (2025, 2026)`), venue `Medical Image Analysis`, DOI `10.1016/j.media.2026.104439`, arXiv `2610.14105`.
- **Full-text artifacts on disk**:
  - `authoring/bme-205-medicalimage-temporal-diffusion-br/paper.pdf` exists (symlink to prefetched PDF, valid `PDF document, version 1.7`, 13 pages).
  - `authoring/bme-205-medicalimage-temporal-diffusion-br/paper.txt` exists (symlink to prefetched text, `70,897` bytes `>= 14,000` chars).
- **Upstream repository on disk**:
  - `authoring/bme-205-medicalimage-temporal-diffusion-br/upstream-repo/` exists (symlink to prefetched checkout) with exact `git rev-parse HEAD == a5004318e22fe06387c717c70587ee96d8be7662`, matching `seed_spec.json["head_sha"]`.
- **Provenance mapping (`PROVENANCE.md`)**:
  - Concretely maps Paper §§3.1–6, Fig. 1A, Eqs. (1–8), and Algorithm 1 to upstream repo files (`data_engine/util/bolus_simulation.py`, `data_engine/vsystem/*`, `data_engine/step1_generate_projections.py`, `data_engine/step2_compose_xca.py`, `data_engine/step3_add_poisson_noise.py`, `models/bridge.py`, `losses.py`, `inference.py`, `evaluate.py`) with a clear trim log.
- **Substantive critical-path integration**:
  - `environment/bolus_simulation.py` preserves upstream `GammaVariate`, `VesselNode`, and the two-pass Murray's-law/dispersion `compute_contrast_dynamics` directly from `upstream-repo/data_engine/util/bolus_simulation.py`, wrapped by `propagate(c, q)`.
  - `environment/inference.py` preserves `_residual_from_pair(..., boost=0.5)` from upstream `inference.py` and integrates `response`, `fields`, `render`, and `predict_sequence`.
  - Both `CONTRACT.md` and `tests/synth_regimes.py` implement the exact calibrated log-processed X-ray fluoroscopy quantum noise law `sigma * (128 / clip(I, 96, 255)) ** 0.85` from `upstream-repo/data_engine/step3_add_poisson_noise.py`.
  - Protected prefixes (`4266` bytes of `bolus_simulation.py`, `1544` bytes of `inference.py`) match SHA-256 digests pinned in `tests/ref_ops.py` byte for byte.
  - Dynamic `bolus_simulation.fit` invocation is verified per study and via direct `estimate(case, spy_fit)` (`c2_standalone_bypass == 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- Ran comprehensive case-insensitive scan across the entire `tasks/bme-205-medicalimage-temporal-diffusion-br/` directory covering paper title, authors (`Hao`, `Cantrell`, `Abdalla`, `Ansari`, `Bo Zhou`, `Sweeney`), venue (`Medical Image Analysis`), DOI/arXiv (`104439`, `2610.14105`, `arxiv`, `biorxiv`), repo/tool names (`tdbm`, `V-System`, `psweens`), git hosting URLs (`github`, `gitlab`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches (`ANONYMITY_SCAN_CLEAN`)**.
- `environment/LICENSE` is verbatim standard GPL-3.0 text with no upstream project/author leak.
- `task.toml` has `author_name = "BME-Bench"` and contains no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Biomedical systems authenticity**: Genuine coupled dynamic X-ray coronary angiography (XCA) inverse reconstruction problem combining 3D branching tree bolus transport (Murray's-law segment velocity + path-length dispersion + shared continuous-time peak normalization), supersampled 3D capsule orthographic line-integral response with detector PSF, non-rigid respiratory chest warp, independent respiratory/cardiac/abrupt vessel layer translation, smooth bidirectional spatiotemporal scatter, curved/tapering moving interventional device shadows, and signal-dependent log-fluoroscopy quantum noise. Far removed from any stdin/stdout JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & runtime contract**:
  - `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user, pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), sets `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline and deterministically on CPU (`task.toml`: `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
  - Resource usage well within limits: Harbor oracle peak RSS `0.407 GiB <= 3.0 GiB` and verifier wall time `70.63 s <= 600.0 s` (`8.5x` safety margin).

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit (PASS)

- **Non-triviality & no recipe leakage**: `CONTRACT.md` specifies inputs, physical forward definitions, bounds, nuisance physics, and exact SLA formulas/ceilings without leaking closed-form solver recipes. The coupled non-convex inverse problem over noisy, scatter- and wire-corrupted fluoroscopy cines with abrupt vessel jumps and invisible distal leaves is neither self-fuzzable nor self-certifiable.
- **Wrong-control discrimination** (verified in `authoring/bme-205-medicalimage-temporal-diffusion-br/b-controls/controls_summary.json` and `b-controls/strong_competent_baseline/`):
  - `c1_nop`: `reward = 0.0` (`4/81`).
  - `c2_standalone_bypass`: `reward = 0.0` (`8/82`, caught by `F_api_antibypass` and all 10 SLA checks).
  - `c3_decoupled_naive`: `reward = 0.0` (`72/82`, fails 10/10 SLAs).
  - `c4_strong_competent_baseline`: genuinely competent two-stage classical solver (10-param Huber IRLS non-rigid warp + 7-term scatter basis + respiratory harmonic smoothing + harmonic respiratory/cardiac vessel shift IRLS + 18-param L-BFGS-B branch transport fit with `(start, beta, gain)` grid init + outer re-estimation). Passes all 72 structural/API checks and **fails all 10/10 quantitative SLA checks** across all 5 axes (`3.5x–27.2x` above ceiling), confirming genuine difficulty across all 12 hidden regimes.
- **Oracle audit (`solution/solve.sh`, `solution/transport.py`, `solution/reconstruction.py`)**:
  - Zero cheating, zero `/tests/` inspection, zero hardcoded test data. Cleanly trims starter files at `# === extension ===` and appends principled physics-based inverse transport and joint registration/nuisance-separation solvers.
- **Oracle headroom**: All 10 continuous SLA axes sit cleanly between `+15.2%` and `+22.6%` (`>= 15%`), with zero flaky host-load microbenchmarks.

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts (PASS)

Directly inspected native Harbor 0.28.0 artifacts (all task file mtimes `<= 2026-12-30 17:11:46 +0800` precede the Harbor runs at `17:17:23` / `17:17:53 +0800`, and both trials share identical `task_checksum = 2dd2afb2f0d0e6b249adc7d1a157656e29aeb6a063ba4592801a2d51440acc80`):

- **Oracle** (`synth/b-verify-jobs/bme-205-medicalimage-temporal-diffusion-br-oracle/bme-205-medicalimage-temporal-di__5h8NqJu/`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `82/82` passed (`0` failed) across all 18 families (`F_integrity`, `F_api_antibypass`, `R01`–`R12`, `F_physical_bounds`, `F_determinism_independence`, `F_quantitative_slas`, `F_resources`), `elapsed_sec = 70.63 s`, `peak_rss_gib = 0.407 GiB`.
  - SLA metrics:
    - `anatomy_rmse`: pooled `0.06331 <= 0.08` (`+20.9%`), worst `0.09552 <= 0.1164` (`+17.9%`, `R07`)
    - `vessel_density`: pooled `0.01102 <= 0.014` (`+21.3%`), worst `0.01394 <= 0.018` (`+22.6%`, `R07`)
    - `temporal_change`: pooled `0.03023 <= 0.0378` (`+20.0%`), worst `0.04190 <= 0.0494` (`+15.2%`, `R07`)
    - `distal_enhancement`: pooled `0.02099 <= 0.0258` (`+18.6%`), worst `0.03116 <= 0.0398` (`+21.7%`, `R06`)
    - `mask_dice_loss`: pooled `0.00670 <= 0.0084` (`+20.2%`), worst `0.00918 <= 0.0112` (`+18.1%`, `R04`)
- **Nop** (`synth/b-verify-jobs/bme-205-medicalimage-temporal-diffusion-br-nop/bme-205-medicalimage-temporal-di__FsmnaET/`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `4/81` passed (`77` failed), `elapsed_sec = 8.09 s`, `peak_rss_gib = 0.303 GiB`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Zero-tolerance inclusive physical bounds & strict arrival ordering**: Verified `tests/run_verifier.py` (`_validate_prediction`) enforces exact inclusive ranges `q[:G] in [0.4, 2.0]`, `start in [-0.03, 0.23]`, `beta in [0.055, 0.21]`, `gain in [5.0, 16.0]`, `warp in [-5.0, 5.0]`, `shift in [-6.0, 6.0]`, strict `t0[1:] > t0[parent]`, `U in [0, 1+1e-10]`, `B, V in [0, 255]`, and `<= 1e-9` agreement with protected `ref_ops.render`, matching `CONTRACT.md` verbatim.
2. **Distal leaf set `L` with invisible tips & duplicate sparse response rows**: Verified `tests/run_verifier.py` computes `leaves = sorted(set(range(N)) - set(case["parent"].tolist()))` (including leaves omitted from sparse response in `R11_overlapping_invisible_tips`) and `ref_ops.response` sums duplicate `(pixel, node)` entries via `csr_matrix`, exactly matching `CONTRACT.md`.
3. **Strict mask threshold `> 20`, temporal difference `D`, and unrounded pooled/worst aggregation**: Verified `tests/run_verifier.py` uses `np.diff(V, axis=0)` (no dt division or wrap), strict `V > 20.0` / `v > 20.0` with `0.0` on double-empty masks, arithmetic mean over 5 studies per regime then pooled mean and `np.argmax` worst regime (first on ties) over 12 regimes, compared unrounded in float64 against all 10 `CONTRACT.md` ceilings. Also verified `tests/synth_regimes.py` generates all ground-truth states strictly inside contract bounds with `clean_I = bg_gt - 0.5 * V_gt` well below the `V_gt == 255` clip threshold.

---

## Final Decision

All mandatory iron-law, real-systems authenticity, anonymity, fairness, headroom, control-discrimination, and native Harbor 0.28.0 receipt checks passed with **0 defects**. Approved as **`ready_for_luna`** (`score = 96`).
