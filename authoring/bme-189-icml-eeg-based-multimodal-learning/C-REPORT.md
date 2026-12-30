# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-189-icml-eeg-based-multimodal-learning`

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Verification — PASS

| Check | Evidence Verified | Status |
|---|---|---|
| Publication Year | `seed_spec.json`: `pub_year = 2026` (ICML 2026, PMLR 306) | PASS |
| Full-Text Paper PDF | `authoring/.../paper.pdf` exists on disk (`3.6 MB`, valid PDF v1.7, `21` pages) | PASS |
| Full-Text Paper TXT | `authoring/.../paper.txt` exists on disk (`82,059` bytes `>= 14,000` chars) | PASS |
| Provenance Crosswalk | `PROVENANCE.md` maps §2.2 (Eqs 1–3, A.1, A.2.2), §3.1 (Eqs 5–8, A.3.2, Alg 1 lines 6–13), §3.2 (Eqs 9–10, A.2, Alg 1 lines 1–5), Eq 4/25/27–29 (Alg 1 line 14), and §§4–4.5/B–C directly to `lib/lorentz/manifold.py`, `lib/lorentz/layers/LMLR.py`, `nets/HMultimodalNet.py`, `nets/batchnorm.py`, `nets/GyroBNH.py`, and `main-Multimodal.py` | PASS |
| Official Upstream Repo | `authoring/.../upstream-repo/` exists with exact `git rev-parse HEAD == abf2a7ebc82ca0b86cced7914706865262e0ac42` (clean tree, all crosswalk files confirmed present) | PASS |
| Critical-Path Source Integration | `environment/lib/lorentz/manifold.py`, `environment/lib/lorentz/LMLR.py`, and `environment/nets/HMultimodalNet.py` directly execute upstream `CustomLorentz`, `LorentzMLR`, `EEGEncoder`, `HypLinear`, `HypLayerNorm`, `CurvatureAwareCrossAttention`, `HyperbolicFusionModule`, and `HMultimodalNet`. Verifier enforces SHA-256 on 7 untouched files, canonical stripped-AST checks on both editable files, and runtime call-count instrumentation (`similarity >= 4`, `mid_point >= 19`). Role B proved `standalone_bypass == 0.0` (`14/48` pass, 9 families failed). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — PASS

- **Agent-Visible Files & Full Task Tree Scan** (`tasks/bme-189-icml-eeg-based-multimodal-learning/**`):
  - Zero matches for paper title, author surnames/names, venue (`ICML`, `PMLR`, `Seoul`), DOI, arXiv/bioRxiv ID (`2604.12579`), GitHub/GitLab URL, upstream repo slug (`zhourunhe`, `eeg-moce`), or benchmark seed slug (`bme26`, `d6db9d`).
  - Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - No task-root `README.md` exists; `environment/LICENSE` properly preserves the upstream CBCR License 1.0 notice for non-commercial redistribution.
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`.
  - No `[verifier.environment]` section.
  - Clean resource limits: `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Runtime Hygiene — PASS

- **Authentic Biomedical Engineering Computation**:
  - Grounded directly in the upstream hyperbolic multimodal physiological fusion network (`HMultimodalNet`), repairing two concrete mathematical discrepancies between the paper and released code: intrinsic Riemannian Fréchet mean on $\mathbb{H}^D_k$ (`CustomLorentz.mid_point`) and negative squared intrinsic geodesic similarity (`CurvatureAwareCrossAttention.similarity`).
  - Couples calibrated hyperbolic EEG/EOG/chin-EMG multimodal fusion with a realistic 100 Hz polysomnography telemetry inverse and two-track replay compression problem featuring cross-talk electrode mixing (`mix`), integer sample clock delays (`1..99`), full `300x300` colored/hum/cross-correlated noise covariance (`cov`), coupled semi-Markov physiological microstate dwell + hardware contact dynamics, partial/total lead dropouts (`mask == 0`), and temporally coherent two-track decoding preserving waveforms, missing-lead conditional expectations, motif changes, directed hyperbolic routing, latent tangent vectors, and MLR probes.
  - Clearly neither a stdin/stdout JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Dockerfile & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OpenMP/PyTorch limits (`OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), installs no network dependencies, and executes 100% offline deterministically on CPU `float64`.
  - Verified memory footprint: peak RSS `1859.42 MiB <= 3072 MiB` (`<= 3 GiB`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit — PASS

- **Non-Triviality & No Recipe Leakage**:
  - Problem cannot be solved by self-fuzzing or a convex KKT shortcut; it requires convergent Riemannian Fréchet optimization on $\mathbb{H}^D_k$, exact coupled HSMM-HMM forward-backward smoothing with `300x300` Cholesky whitening across 4 hardware states and 8 sensor retention masks, and non-myopic joint 6-objective temporally coupled two-track sequence optimization.
  - `environment/CONTRACT.md` specifies the acquisition law, hyperbolic geometry requirements, bank tolerances, and all 12 inclusive loss ceilings clearly without leaking closed-form solution recipes (no MM/IRLS iteration formula, Cholesky gain-product factorization, or pair-DP recurrence).
- **100% Fairness & Oracle Headroom**:
  - Every tested invariant, unit/scaling convention, bank validation check, behavioral invariance check (read-only arguments, `mask == 0` full blackout, boundary delays `1`/`99`, deterministic repeatability, batch permutation equivariance), metric definition, and ceiling is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
  - Minimum oracle headroom across all 12 continuous SLAs is **17.07%** (`readout` max-regime: `0.03184 <= 0.0384`), with pooled headroom `23.73%–39.54%` and max-regime headroom `17.07%–38.45%` — all `>= 15%` with zero flaky host-load microbenchmarks.
- **Discrimination Controls (`B-REPORT.md`)**:
  - `nop`: `0.0` (`12/45`, 9 families failed)
  - `standalone_bypass`: `0.0` (`14/48`, 9 families failed)
  - `decoupled_static`: `0.0` (`31/48`, 7 families failed)
  - `single_track`: `0.0` (`31/48`, 7 families failed)
  - `wave_only` (strong competent baseline: exact geometry + exact HSMM-HMM FB + exact 2-track Wave+Gap DP): `0.0` (`41/48`, 4 families failed)
  - `greedy` (strong competent baseline: exact geometry + exact HSMM-HMM FB + myopic step-by-step 6-loss 2-track decoder): `0.0` (`39/48`, 5 families failed)
- **Solution Integrity**:
  - Inspected `solution/solve.sh`, `solution/inference.py`, and `solution/replay.py`: clean, general implementation modifying only the 3 contract-permitted method bodies; zero `/tests/` access or hardcoding.

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks — PASS

### Verified Harbor 0.28.0 Receipts (Fresh, Matching Frozen Task State)
- **Task File Timestamps**: All task files frozen by `2026-12-30T14:00:29+08:00` (`06:00:29Z`), preceding Harbor oracle start (`2026-12-30T06:14:35Z`) and nop start (`2026-12-30T06:16:58Z`). Both trials share identical `task_checksum = 28e87d66d83c3e1aef6e3f87bca0993db6ede5b133e14fd1839fab1ff6842017`.
- **Oracle Trial** (`synth/b-verify-jobs/bme-189-icml-eeg-based-multimodal-learning-oracle/bme-189-icml-eeg-based-multimoda__iEJCYzW`):
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **48/48 pass**, **0 fail** across all 10 families (`F0..F9`), `total_verify_sec = 106.57s` (`5.63x` margin under `600s` timeout), `candidate_recover_sec = 33.70s`, `peak_rss_mib = 1859.42 MiB`.
- **Nop Trial** (`synth/b-verify-jobs/bme-189-icml-eeg-based-multimodal-learning-nop/bme-189-icml-eeg-based-multimoda__VndiyoF`):
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **12/45 pass**, **33 fail** across 9 families (`F1..F9`).

### Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Hyperbolic Geometry & Riemannian Fréchet Gradient (`F1`, `exact_oracle_math.py`)**: Verified `ref_similarity` computes $-k\,\operatorname{acosh}(\max(-\langle p,q\rangle_L/k, 1))^2$ and `frechet_grad_norm` computes the exact tangent-space Minkowski projection $-\bigl(\sum_j w_j \frac{\theta_j}{\sinh\theta_j} x_j - (\sum_j w_j \frac{\theta_j}{\sinh\theta_j}\cosh\theta_j) p\bigr)$ with spacelike norm $\sqrt{\langle g, g\rangle_L}$. All invariance checks (`P in {2,3}`, weight scaling `1e-6..1e5`, boundary zero weights, `eps` invariance, tolerances) match `CONTRACT.md`.
2. **Coupled HSMM-HMM Acquisition Law & Exact Smoother (`regimes.py` & `exact_oracle_math.py`)**: Verified exact alignment between generative sampling in `sample_regime` and forward-backward smoothing in `exact_edge_posterior`: initial state `(p0, dwell, init, h0)` with `t=0` transitions `H[0] ~ contact[S[0], H[-1]]` and `C[0] ~ source[S[0], C[-1]]`; dwell decrement and renewal `renew * dwell` before `H[t+1]` transition; causal delay slicing `waves[m, u_prev, 100-d:]` / `waves[m, u_curr, :100-d]` matching `100*t + n - delay[H[t], m]`; and `mask == 0` emitting pure `log_retain[h, 0]`.
3. **All 6 Metric Formulas & 12 Inclusive Ceilings (`score_regime_tracks` & `CEILINGS`)**: Verified `Wave` (`Fm[C_true[:, 1:]]` indexing yields exact `W(C[t], m)` because `cj[c] == c` for `c < 27`, normalized by 300-entry mean square `waves[m]**2`), `Gap` (pooled over all missing `(b, t, m, sample)` normalized per lead), `Change` (3-lead motif change indicators), `Routing` (all 36 entries of `A` including diagonal), `Latent` (8-D origin logmap `L`), and `Readout` (`R`), all with `ddof=0` population variance (divisor 729) and inclusive `<=` thresholds matching `CONTRACT.md` identically.

---

## 6. Conclusion
Zero defects found across provenance grounding, anonymity, real-BME-systems authenticity, fairness, baseline discrimination, ground-truth math, and native Harbor 0.28.0 receipts. Approved as **`ready_for_luna`** with score **96**.
