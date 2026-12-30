# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-181-ieeetbme-eegdm-learning-eeg-repres` (Round 1)

**Verdict**: **APPROVED (`ready_for_luna`)**  
**Audit Score**: **96 / 100**  
**Defects**: **0**  
**Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)

---

## 1. Iron Law: 2025–2026 Full-Text Paper + Official Repo Grounding & Anonymity

| Check | Result | Evidence |
| --- | :---: | --- |
| Publication year in `(2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026`, venue `IEEE TBME`, DOI `10.1109/tbme.2026.3740193`, arXiv `2508.20705v5`. |
| `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | PASS | `paper.txt` = `67,535` bytes; `paper.pdf` = valid PDF 1.7, 14 pages, `962,831` bytes (`pdfinfo` verified). |
| `PROVENANCE.md` Paper-to-Repo Mapping | PASS | Maps Sections III-A, III-B, III-C1 (Eqs 1–6), III-C2, III-C3, IV-A–D, and Supplement to concrete upstream files (`model.py`, `diffusion/gaussian_diffusion.py`, `train.py`, `Augmentation.py`, `EEG_Encoder_ViT.py`, `preprocessing/*.py`, `generation/generate_synthetic_data.py`, `finetune/*.py`), all verified present on disk. |
| `upstream-repo/` exact `head_sha` | PASS | `git rev-parse HEAD` = `905f73db82d447555aba4e50eabba7496c169df9` (matches `seed_spec.json` and `PROVENANCE.md`). |
| Substantive upstream code on critical execution path | PASS | `environment/model.py` retains verbatim upstream `PCAEmbedder` (`pca_encoder`, `inv_pca_decoder`); `environment/gaussian_diffusion.py` retains verbatim upstream `GaussianDiffusion` (`_extract_into_tensor`, `q_mean_variance`, `q_sample`, `q_posterior_mean_variance`, `p_mean_variance`, `_predict_xstart_from_eps`). `worker.py` instantiates both classes across two isolated persistent processes; `engine.py` invokes `GaussianDiffusion.p_mean_variance` on every record; prefix SHA-256 integrity is enforced by `tests/verify_bme181.py`; `standalone_bypass_target_only` scores `0.0` (`49/82`). |
| Public handoff checksums & no symlinks/archives | PASS | All 9/9 public files match SHA-256 digests in `PUBLIC-HANDOFF.md`; zero symlinks or archives in `tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/`. |
| Day-1 Anonymity & Zero Provenance / Infra Leaks | PASS | Recursive case-insensitive scan over `tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/` returned **zero** leaks of paper title, authors, venue, datasets, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, local usernames, hostnames, internal groups, `/data/shared`, or domestic mirror URLs. |
| `task.toml` compliance | PASS | `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 900.0`. |

---

## 2. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Grounded directly in the upstream EEG patch-PCA + Gaussian latent diffusion architecture (`200 Hz`, `200`-sample 1-second patches, `C=8` common-average-referenced scalp electrodes, `K=20` temporal PCA coordinates, `D=12` neural source coordinates, `R=4` shared ocular/motion nuisance coordinates, `V=3` simultaneous nominal/masked/scaled views). Requires exact joint inference across coupled semi-Markov neural/contact dwell clocks, analog lead-bank polarity reversals (`relay`/`flip`), age-dependent 16-D neural-artifact drift (`drift[a,b,k]`), signed inter-view lead delays, subsampled AR(1) colored sensor noise across masked gaps, multi-patch acquisition outages (pattern 3), unclipped diffusion reverse projection (`engine.reverse`), and calibrated physiological EEG band-power scoring (`[1,4), [4,8), [8,13), [13,31)` Hz). Neither a stdin/stdout JSONL puzzle nor a generic black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins single-threaded BLAS/OMP/MKL/Torch, runs 100% offline deterministically (`max_diff = 0.0` on interleaved determinism), and stays comfortably below the 3 GiB limit (`2022.0 MiB` peak sum RSS across verifier + source + target workers).

---

## 3. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-Triviality & No Recipe Leaks**: `CONTRACT.md` specifies only the generative measurement model, interfaces, invariants, and scoring rules—no closed-form inference recipe is leaked. Exact solution requires handling 800 semi-Markov discrete states coupled with 16-D non-stationary continuous Gauss-Markov episodes, exact AR(1) gap whitening, cross-reset covariance, and compact `(P, 512)` bottleneck serialization between two isolated worker processes.
- **No Oracle Cheating**: `solution/solve.sh` only splices `solution/encoder.inc` (32 lines) and `solution/denoiser.inc` (155 lines) after `# BEGIN SUBMISSION` in `model.py` and `gaussian_diffusion.py`; zero reads of `/tests/`, zero hardcoded seeds or side channels.
- **Discrimination Controls (`b-controls/r1_controls_summary.json` & `B-REPORT.md`)**:
  - `nop`: **`0.0`** (`9/82` pass, fails 6/8 families)
  - `standalone_bypass_target_only`: **`0.0`** (`49/82` pass, fails 4/8 families, 16/17 SLAs; Voltage `2.6626 > 2.14`, Uncertainty `5.2009 > 2.68`)
  - `decoupled_per_patch_no_polarity_no_drift`: **`0.0`** (`50/82` pass, fails 4/8 families, 15/17 SLAs; Voltage `4.4110 > 2.14`, Uncertainty `19.7509 > 2.68`)
  - `r0_winning_strategy_replay` (Round 0 winning strategy): **`0.0`** (`50/82` pass, fails 4/8 families, 15/17 SLAs; Voltage `4.3887 > 2.14`, Uncertainty `19.5620 > 2.68`)
  - `strong_competent_baseline_hmm_viterbi_kalman` (full Round-1 polarity + drift via 32-state HMM + Viterbi-segmented RTS Kalman smoother): **`0.0`** (`52/82` pass, fails 4/8 families, 13/17 SLAs across all 12 regimes; Uncertainty `3.8897 > 2.68`)
- **Fair Oracle Headroom (`>= 15%` on all continuous metrics)**:
  - Pooled headroom: Voltage **36.0%** (`1.3702 <= 2.14`), Detail **33.1%** (`0.5259 <= 0.786`), Gap **25.8%** (`2.1965 <= 2.96`), Spectrum **23.8%** (`0.3711 <= 0.487`), Uncertainty **19.7%** (`2.1515 <= 2.68`, binding).
  - Worst-regime headroom: Voltage **36.4%** (`1.4884 <= 2.34`), Detail **34.0%** (`0.5714 <= 0.866`), Gap **28.7%** (`2.3371 <= 3.28`), Spectrum **24.6%** (`0.3998 <= 0.530`), Uncertainty **17.9%** (`2.4455 <= 2.98`, binding in `r10_early_target_noisy_source`).
  - Zero flaky microbenchmarks: per-call limit is `45s` vs oracle max call `1.032s` (`43.6×` margin); verifier timeout is `900s` vs oracle elapsed `92.63s` (`9.7×` margin).

---

## 4. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Both Harbor receipts were executed cleanly **after** the last task file modification (`2026-12-30 15:01:12 +0800`):

- **`oracle`** (`synth/b-verify-jobs/bme-181-ieeetbme-eegdm-learning-eeg-repres-oracle/bme-181-ieeetbme-eegdm-learning__uJKk3UZ`):
  - Window: `2026-12-30 15:07:13` – `15:09:01` (+0800)
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`82/82` passed** across all 8 families (`elapsed_sec: 92.63`, `peak_rss: 2022.0 MiB`, `max_call: 1.032s`).
- **`nop`** (`synth/b-verify-jobs/bme-181-ieeetbme-eegdm-learning-eeg-repres-nop/bme-181-ieeetbme-eegdm-learning__gSQBufP`):
  - Window: `2026-12-30 15:09:09` – `15:09:34` (+0800)
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`9/82` passed** (`73` failed across 6/8 families, `elapsed_sec: 9.625`).

---

## 5. Direct Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Tweedie / Cumulant Perturbation Response Consistency (`verify_bme181.py:456-481`)**:
   - Under `x_i | s_i ~ N(sqrt(q) F s_i, (1-q) I)` with `F^T F = I_D`, perturbing `x_i` by `±0.0001 F v` shifts the natural parameter `eta_i` by `±(sqrt(q)/(1-q)) * 0.0001 v`, so `r[j] = ((1-q)/sqrt(q)) * (m^+[j] - m^-[j]) / 0.0002` converges to `Cov(s_j, s_i) v`. With `L[p] = Cov(s[p], s[p+1])` (earlier along rows), `j = i-1, i, i+1` yield `L[i-1] v`, `S[i] v`, `L[i]^T v` respectively. `verify_bme181.py` checks these exact formulas within `2e-4` and passes `check_cov=False` on the two perturbed calls, matching `CONTRACT.md` verbatim. Oracle passes `24/24` with worst error `1.54e-5`.
2. **EEG Band-Power Spectrum & Strictly Proper Covariance Uncertainty Metrics (`verify_bme181.py:249-283`)**:
   - `Spectrum` uses unnormalized 200-point `np.fft.rfft` (1 Hz bin resolution at 200 Hz), positive integer bins `slice(1,4)`, `slice(4,8)`, `slice(8,13)`, `slice(13,31)`, divides summed `|X|^2` by `20000.0`, takes `log1p`, and averages squared differences over patches, electrodes, and bands—matching `CONTRACT.md` verbatim.
   - `Uncertainty` forms `G[p]` using the lower triangle (`np.linalg.eigh(G, UPLO="L")`), rotates `[m[p]-s[p], m[p+1]-s[p+1]]`, sets `w = sqrt(lam + 0.01)`, and averages `w + (e^2 + 0.01) / w` across all adjacent pairs and `2D` coordinates—matching `CONTRACT.md` verbatim.
3. **Semi-Markov Clock Countdown Monotonicity & Independent Reference Cross-Check (`verify_bme181.py:224-230`, `exact_ref.py`, `workloads.py`)**:
   - Countdown monotonicity `H[:-1, 1:, 1:] - H[1:, :-1, :-1] <= 1e-8` exactly enforces `H[p,i,j] <= H[p+1,i-1,j-1] + 1e-8` for `i,j >= 1`.
   - Episode age indexing (`drift[a,b,k]` for `k = 0..L-2`), simultaneous-expiry old-opposite-label renewal, and contact-only relay flip rules match verbatim across `CONTRACT.md`, `workloads.py:sample_record`, `exact_ref.py:exact_infer`, and `solution/denoiser.inc`. Blind Role B `exact_ref.py` and Role A `oracle` agree to `<= 8.99e-10` on `cal_p4/p6/p7`, `<= 2.60e-7` on `cal_p30`, `<= 1.77e-9` on `code_reuse_multi_xt`, and `<= 1.19e-9` across all 12 scored `H` checks (vs `2e-5` tolerance).

---

## 6. Final Decision

Zero defects identified. All authenticity, provenance, anonymity, fairness, discrimination, and Harbor 0.28.0 receipt criteria are met. Approving **`ready_for_luna`** with score **96 / 100**.
