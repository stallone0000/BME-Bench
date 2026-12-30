# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-176-iclr-autoregressive-visual-decodin`

**Verdict**: **APPROVED (`ready_for_luna`)**  
**Score**: **96 / 100**  
**Defects**: `0`  
**Subdomain / Stack**: `T07_NRE` / `neuro-signal` (CPU-only, `bmebench-base-neuro-signal:arm64`)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification
- **Seed & Metadata (`seed_spec.json`)**: `pub_year = 2026` (within 2025–2026), ICLR 2026, arXiv:2602.22555v2, official repo `https://github.com/ddicee/avde`, `head_sha = 3be06a90ae69932c203bf4ae45d90803d8e752ed`.
- **Full-Text Paper on Disk**:
  - `authoring/bme-176-iclr-autoregressive-visual-decodin/paper.pdf`: exists, valid PDF v1.7 (`20 MiB`).
  - `authoring/bme-176-iclr-autoregressive-visual-decodin/paper.txt`: exists, `60,232` bytes (`>= 14,000` chars), confirmed complete ICLR 2026 full text (abstract through page 23 appendix figures).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping from Paper Sections/Equations/Figures (§2.1 Eq. 1–3 & Fig. 2, §2.2 Eq. 4–5, §2.3 Eq. 6–8, §3.1–3.6, Appendix B–E) to upstream files (`models/var_eeg.py`, `models/basic_var.py`, `models/quant.py`, `models/helpers.py`, `models/labram.py`, `models/vqvae.py`, `eeg_data/preprocess_utils.py`, `trainer_eeg.py`), including exact one-based line extraction ranges and offline calibration reproducibility details.
- **Official Upstream Repo & Critical-Path Integration**:
  - `authoring/bme-176-iclr-autoregressive-visual-decodin/upstream-repo/` exists with exact `git rev-parse HEAD == 3be06a90ae69932c203bf4ae45d90803d8e752ed`.
  - Substantive source code vendored directly onto the critical execution path:
    - `environment/models/var_eeg.py`: 85.4% exact line match to upstream `models/var_eeg.py` (`VAREEG`, `SharedAdaLin`, `forward`, `get_logits`, block-causal attention masking).
    - `environment/models/basic_var.py`: 91.8% exact line match (`AdaLNSelfAttn`, `SelfAttention` with KV caching, `FFN`, `AdaLNBeforeHead`).
    - `environment/models/quant.py`: 88.8% exact line match (`VectorQuantizer2`, `embed_to_fhat`, `get_next_autoregressive_input`, `f_to_idxBl_or_fhat`).
    - `environment/models/helpers.py`: 85.0% exact line match (`DropPath`, `drop_path`).
  - Role B's `ctrl2_standalone_bypass` (`reward = 0.0`, `12/31` passed) confirms bypassing the vendored backbone via `calibration.screen` fails immediately under `RenderMonitor`, masked consistency, and weight-perturbation sensitivity checks.

## 2. Day-1 Anonymity & Zero Provenance Leak Check
- **Agent-Visible Files (`instruction.md`, `environment/**`)**: Regex scan confirmed **zero** leaks of paper title, author names, venue (`ICLR`), DOI, arXiv/bioRxiv ID, commit SHA, or GitHub/GitLab URLs. No task-root `README.md` present.
- **Entire Task Tree (`tasks/bme-176-iclr-autoregressive-visual-decodin/`)**: Regex scan confirmed **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary Payload (`environment/instrument.npy`)**: Inspected raw NumPy header (`{'descr': '<f4', 'fortran_order': False, 'shape': (76049,)}`, `304,324` bytes); pure float32 parameter vector with zero embedded metadata or strings.
- **File Integrity & `task.toml`**:
  - All 13 public file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
  - All 6 frozen files and `models/var_eeg.py` prefix match `tests/verify.py` SHA-256 constants byte-for-byte.
  - `task.toml` has `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

## 3. Real-BME-Systems Authenticity Audit
- **Container & Resource Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically (`max_repeat_diff = 0.00e+00`).
  - Peak RSS verified at `847.95 MiB` (`<< 3072 MiB` budget); CPU-only (`gpus = 0`, no GPU compose file required).
- **Authentic Biomedical Engineering Computation**:
  1. **Multi-Run RSVP EEG Evoked-Potential Inverse Problem (`inverse.infer`)**: Overlapping 1000 ms (200-sample @ 200 Hz) multi-phasic ERPs at `isi = 20..40` samples (100–200 ms SOA), stationary AR(1) temporally colored + volume-conduction spatially correlated background noise, 29 physiological/acquisition nuisance modes (DC offsets, polynomial drifts, frontal EOG blinks/saccades, posterior alpha & central beta oscillations, 50/60 Hz line pickup), run-varying electrode dropout (`live`) and impedance gain (`gain`), inter-run target neural variability (`scatter`), and non-stationary Markov slot transitions. Requires exact spatiotemporal whitening, joint deconvolution/nuisance marginalization, and coupled marginalization over target paths and the shared latent visual code.
  2. **Multi-Scale Autoregressive Visual Rendering (`VAREEG.render`)**: Executes the vendored frozen `VAREEG` transformer (`AdaLNSelfAttn`, KV-cached `SelfAttention`, `AdaLNBeforeHead`) and `VectorQuantizer2` (`get_next_autoregressive_input` / `embed_to_fhat`) across 4 spatial scales (`1×1 → 2×2 → 4×4 → 8×8`) using soft token barycenters.
  - Genuine neuro-signal engineering system; not a stdin/stdout JSONL puzzle or black-box `model.fit()` wrapper.

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit
- **Non-Triviality & Anti-Leak**: Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem. `CONTRACT.md` specifies the forward phantom acquisition law, rendering consistency definition, and six risk metrics without leaking the closed-form inference or KV-cached rendering algorithms.
- **Fairness**: Every tested requirement, unit/coordinate convention, boundary condition (`N=1..320`, `isi=20..40`, `rho in [0,1)`, `scatter in (0,1)`, negligible `initial`, `|M| <= 12`, `|render| <= 10`, chunk size `<= 96`, cache clearing, immutability), consistency tolerance (`<= 2e-4`), metric formula, and passing limit is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
- **Oracle Headroom**: Verified directly from Harbor `oracle` `verifier/results.json`:
  - Pooled headrooms: `coord +22.6%`, `brier +20.2%`, `logloss +20.3%`, `contrast +23.1%`, `loc +20.1%`, `false +19.1%`.
  - Worst-regime headrooms: `coord +22.7%`, `brier +22.3%`, `logloss +22.6%`, `contrast +21.9%`, `loc +18.8%`, `false +17.7%`.
  - All 6 metrics sit cleanly above the `>= 15%` fair headroom bar (17.7%–23.1%).
- **Discrimination Controls (`authoring/.../b-controls/`)**: Inspected control implementations and `b-controls/out/summary.json`:
  - `ctrl1_nop`: `0.0` (`11/31` passed).
  - `ctrl2_standalone_bypass`: `0.0` (`12/31` passed; blocked by backbone/quantizer hooks, consistency, and weight-perturbation sensitivity).
  - `ctrl3_decoupled_naive`: `0.0` (`18/36` passed; fails all 6 acquisition families + `pooled_sla`).
  - `ctrl4_strong_vb_hmm` (**Genuinely Competent Heuristic Baseline**: valid `VAREEG.render` + exact AR(1)/spatial whitening + exact Woodbury nuisance + 6-flash deconvolution + exact live/gain/scatter + 20-step Mean-Field VB with exact HMM forward-backward): `0.0` (`21/36` passed; fails **all 6 acquisition families (12/12 regimes)** and `pooled_sla` on `brier=0.547>0.385`, `logloss=1.821>0.755`, `false=0.243>0.187`).
  - `ctrl5_strong_ablation_trans_scatter` (exact $6^6$ Bayes ignoring `transition` & `scatter`): `0.0` (`28/36` passed; fails 5/6 acquisition families + `pooled_sla`).
- **Oracle Cleanliness (`solution/solve.sh`)**: Copies `solution/inverse.py` and appends `solution/render.py` below the extension marker in `models/var_eeg.py`. Does not read `/tests/` or cheat.

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks
### Harbor 0.28.0 Artifacts Verified (No Redundant Re-Run)
- **Oracle (`bme-176-iclr-autoregressive-visual-decodin-oracle/bme-176-iclr-autoregressive-visu__Qf5HiFv`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `reward_valid: true`
  - `verifier/results.json`: `36/36` passed across all 10 families (`12` quantitative regimes × `320` groups, `6` pooled SLAs, `11` integrity/anti-bypass, `5` boundary/stability, `2` resource/determinism), `runtime_sec = 90.983s` (`6.59×` headroom vs `600s` verifier timeout), `peak_rss_mib = 847.95 MiB`, `max_regime_consistency = 3.70e-06 <= 2e-4`.
- **Nop (`bme-176-iclr-autoregressive-visual-decodin-nop/bme-176-iclr-autoregressive-visu__cjGCZkT`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `reward_valid: true`
  - `verifier/results.json`: `11/31` passed (`20` failed with `NotImplementedError`), `runtime_sec = 3.145s`, `peak_rss_mib = 709.10 MiB`.

### Ground-Truth Spot-Checks (`tests/verify.py` vs `environment/CONTRACT.md`)
1. **Stationary AR(1) + Spatial Noise Law (`verify.py` L413–418 vs `CONTRACT.md` Phantom law)**: Verified `eps[:, :, 0] = (z0 @ L_cov.T) / sqrt(1 - rho^2)` and `eps[:, :, t] = rho * eps[:, :, t-1] + innov @ L_cov.T` yield exact covariance `cov[c,d] * rho^|t-u| / (1 - rho^2)` including `rho = 0` (`0^0 = 1`), matching `CONTRACT.md` and `solution/inverse.py` whitening identically.
2. **Masked `VAREEG.forward` Consistency & `RenderMonitor` (`verify.py` L466–484, L520–569 vs `CONTRACT.md` Required outputs)**: Verified area-interpolated context construction, `model.forward(x_ctx, cond)`, full-softmax barycenter `probs @ quant.embedding.weight`, `quant.embed_to_fhat(..., all_to_max_scale=True, last_one=False)`, `<= 2e-4` tolerance, and hook monitoring accepting either `get_next_autoregressive_input` or `embed_to_fhat` without interference from the consistency check.
3. **Six Float64 Risk Metrics & Post-Sqrt Pooling (`verify.py` L797–856 vs `CONTRACT.md` Binary grading)**: Verified all six formulas (`coord`, `brier`, `logloss`, `contrast`, `loc`, `false`), `[-1, 1]` clipping of final rendered map `V[j]`, `max(1e-12, p_true)` floor, exact limits, and arithmetic mean pooling across the 12 regimes *after* per-regime square roots.

---

## Final Decision
All hard-reject gates pass with zero defects and high engineering rigor. Approving **`ready_for_luna`** (score **96/100**).
