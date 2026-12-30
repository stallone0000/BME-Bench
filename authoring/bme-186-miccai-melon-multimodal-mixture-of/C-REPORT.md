# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-186-miccai-melon-multimodal-mixture-of`, Round 1)

## Verdict Summary

- **Status**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0`
- **Harbor 0.28.0 Oracle Receipt**: `1.0` (`17/17` cases passed, `8/8` families, `79.55 s`, `1081.98 MiB` peak RSS, `exception_info: null`)
- **Harbor 0.28.0 Nop Receipt**: `0.0` (`2/17` cases passed, `exception_info: null`)
- **Real-BME-Systems Authenticity**: **Verified**
- **Anonymity & Provenance Hygiene**: **Clean**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding Audit

| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json` confirms `pub_year: 2025`, MICCAI 2025 (`arXiv:2503.11695`). | PASS |
| Full-text `paper.pdf` & `paper.txt` | `authoring/.../paper.pdf` resolves to a valid PDF v1.5 (`1,895,863` bytes); `paper.txt` resolves to `28,505` chars (`>= 14,000` threshold). | PASS |
| `PROVENANCE.md` mapping | Maps concrete Paper Sections/Figures/Equations (§2.1 Fig. 1a, §2.2 Eqs. 1–2 & Fig. 1b, §3.1–§4 Tables 1–2) to exact upstream repo files (`data/preprocess.py`, `melon/model/mixture_of_experts/modeling_time_moe.py`, `melon/model/model.py`, `melon/utils/dataset.py`) and traces every delivered task file plus Round 1 extensions. | PASS |
| `upstream-repo/` & exact `head_sha` | `git -C authoring/.../upstream-repo rev-parse HEAD` equals `f21dfa3428dccd36c216652dc40b157644a2a9d0`, matching `seed_spec.json` and `PROVENANCE.md`. | PASS |
| Substantive source-code integration on critical path | Direct code comparison verifies `environment/experts.py` (`InputEmbedding`, `RMSNorm`, `TemporalBlock`, `SparseExpertsLayer`) adapts lines 172–339 of `modeling_time_moe.py`; `environment/readout.py` (`Temporal`, `Spectrum`, `Fusion` with whole-shift `MultiheadAttention` and 4 independent sigmoid heads) adapts `melon/model/model.py`; `environment/preprocess.py` (`create_spectrogram`, `compute_window_features`) adapts `data/preprocess.py`. Hidden verifier enforces SHA-256 checksums of `experts.py` (`fc681668...`) and `readout.py` (`dbeacc4e...`), runtime call tracing of `preprocess.restore`/`compute_window_features`/`create_spectrogram` and unmodified `readout.Fusion` in `eval()` mode, and zero monkeypatching. Role B verified `ctrl2_bypass == 0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Automated Leak Scan**: Case-insensitive regex scan across every file in `tasks/bme-186-miccai-melon-multimodal-mixture-of/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title (`melon`), authors, venue (`miccai`), DOI, arXiv ID (`2503.11695`), GitHub/GitLab URLs (`iheallab`), `time_moe`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and task ID (`bme-186`) yielded **zero matches**.
- **License Hygiene**: `environment/COPYING` contains standard GPLv3 text and `environment/NOTICE` contains an anonymous GPLv3 modification notice with zero upstream title/author/URL leaks.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Biomedical Engineering Authenticity**: Authentic 20 Hz triaxial wrist-accelerometry restoration and downstream multimodal mobility readout in critical-care monitoring. The task couples:
  1. Per-epoch unknown integer + fractional clock misalignment (`k[j] in {0,1,2,3}`, `f[j] in [0.10, 0.90]`) with cross-epoch delayed-tap history carry (`U[t], U[t-1], U[t-2]`) and quadratic shock terms (`U|U|/0.1`);
  2. Piecewise-linear 12×3 mechanical transfer gains across knots `0, 1200, ..., N`;
  3. Clean-motion-driven nonlinear directional contact (`m[t]`) and scalar loading (`c[t]`) state modulation;
  4. Unflagged multi-sample electronic disturbances and internal 1–5 sample NaN packet losses;
  5. Aligned float64 temporal summary features (`A`), Tukey-windowed log-power spectrograms (`D`), and frozen upstream sparse Mixture-of-Experts + whole-shift multi-head attention mobility scoring (`P`).
- **Container & Offline Determinism**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, retains the default `root` user, caps BLAS/OMP/Torch threads to `2`, disables GPU (`CUDA_VISIBLE_DEVICES=""`), and runs 100% offline and bit-deterministically (pre/post probe max diff `0.0` across `X, A, D, P`, peak RSS `1081.98 MiB <= 1280 MiB <= 3 GiB`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Non-Triviality & Anti-Leak**: The inverse problem is coupled, non-convex, and non-trivially underdetermined without exploiting all structural physics (fractional clock sync + PWL knot coupling + nonlinear `(m, c)` unmixing + robust outlier/gap recovery + spectral-temporal denoising). `environment/CONTRACT.md` specifies the forward acquisition model, array definitions, tolerances, and acceptance criteria cleanly without leaking any inverse solver recipe.
- **`solution/` Integrity**: `solution/solve.sh` only copies `/solution/{preprocess,model}.py` into `/workspace`; zero references to `/tests` or verifier internals across `solution/`.
- **Oracle Headroom (`>= 15%` across all 6 continuous metrics)**:
  - `quiet_rms`: mean `0.001132 <= 0.001340` (`15.5%`), max `0.001336 <= 0.001705` (`21.6%`)
  - `active_de`: mean `0.071225 <= 0.123000` (`42.1%`), max `0.098926 <= 0.150000` (`34.0%`)
  - `loss_rms`: mean `0.361671 <= 0.550000` (`34.2%`), max `0.480894 <= 0.650000` (`26.0%`)
  - `a_mae`: mean `0.016029 <= 0.020900` (`23.3%`), max `0.021744 <= 0.027700` (`21.5%`)
  - `d_rms`: mean `1.192332 <= 1.640000` (`27.3%`), max `1.417671 <= 1.990000` (`28.8%`)
  - `p_mae`: mean `0.001082 <= 0.002100` (`48.5%`), max `0.001546 <= 0.002900` (`46.7%`)
  - Runtime: `79.55 s` vs `540 s` internal / `600 s` Harbor budget (`6.79×` / `7.54×` headroom; zero flaky host-load microbenchmarks).
- **Verified Round 1 Discrimination Controls (`authoring/.../b-controls/r1/`)**:
  - `ctrl1_nop`: `0.0` (`2/17`)
  - `ctrl2_bypass`: `0.0` (`2/17`)
  - `ctrl3_naive`: `0.0` (`4/17`, fails all 6 axes)
  - `ctrl4_strong_competent`: `0.0` (`4/17`, fails all 6 axes)
  - `ctrl5_strong_r1_decoupled`: `0.0` (`4/17`, genuinely strong R1 baseline with per-epoch `(k, f)` fractional search + PWL 12-ch IRLS + cubic spline + STFT Wiener, omitting only `(m, c)` — fails all 6 axes across 7/8 families: `quiet_rms=0.00455`, `active_de=0.19865`, `loss_rms=1.48478`, `a_mae=0.07663`, `d_rms=4.22061`, `p_mae=0.00989`)
  - `ctrl6_r0_winner` (Round 0 winning `gpt-6.2-sol medium` strategy): `0.0` (`4/17`, fails all 6 axes across 7/8 families: `quiet_rms=0.03729`, `active_de=1.53350`, `loss_rms=1.80031`, `a_mae=1.56756`, `d_rms=17.04117`, `p_mae=0.26045`)

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks

### Harbor Receipt Verification (No Redundant Re-Run Needed)
- Timestamps verified: latest task/verifier file edit (`tests/hidden_bench.py`, `2026-12-30 15:04:14 +0800`) strictly precedes both Harbor 0.28.0 runs (`oracle` finished `15:05:54 +0800`, `nop` finished `15:06:28 +0800`).
- **Oracle** (`synth/b-verify-jobs/bme-186-miccai-melon-multimodal-mixture-of-oracle/bme-186-miccai-melon-multimodal__bawL564/`):
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: `17/17` passed across all 8 families (`structural_and_determinism`, `timing_jumps`, `nonlinear_coupling`, `gain_nonlinearity`, `disturbance_loss`, `denoising_bandwidth`, `combined_stress`, `aggregate_means`), `elapsed_sec: 79.55`, `peak_rss_mib: 1081.98`.
- **Nop** (`synth/b-verify-jobs/bme-186-miccai-melon-multimodal-mixture-of-nop/bme-186-miccai-melon-multimodal__urmzm3K/`):
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: `2/17` passed (frozen SHA-256 and resource budget), `15/17` failed cleanly on `NotImplementedError`.

### Ground-Truth Spot-Checks (`tests/hidden_bench.py` vs `environment/CONTRACT.md`)
1. **Timing, Cross-Epoch Tap Carry & Nonlinear `(m, c)` Transfer (`_forward_mechanical_transfer`)**:
   - Exact match to `CONTRACT.md` equations 1–4: `k[j] in {0,1,2,3}`, `f[j] in [0.10, 0.90]`, zero padding for negative indices, `U[t]` computed per epoch before constructing `Z[t] = [U[t], U[t-1], U[t-2], U[t]|U[t]|/0.1]` so delayed taps automatically carry across epoch boundaries using their own sample's epoch, piecewise-linear knot interpolation across `0, 1200, ..., N`, and exact recurrences `m[-1]=S[0]`, `c[-1]=0`, `m[t]=0.975 m[t-1]+0.025 S[t]`, `c[t]=0.982 c[t-1]+0.018 e[t]/(e[t]+0.038^2)`, `pickup[t]=(1+0.70 c[t])(F[t]+0.65 m[t](m[t]^T F[t]))`.
2. **Aligned Views & Frozen Readout (`reference_views`, `reference_readout`, `evaluate_call`)**:
   - Exact match to `CONTRACT.md`: `M = N/600`, windows `[600j, min(600j+1200, N))`, `ddof=1` SDs, clipped `arcsin(x/vm)` in degrees, zero-DC `rfft` lowest-index tie break (0 for constant magnitude), periodic Tukey(0.25) 64-point `spectrogram` with 32 overlap, constant detrend, spectrum scaling, PSD mode, `10 log10(Sxx + 1e-10)` right-padded with `-100.0` dB to 36 columns, and exact tolerances (`X: 1e-12`, `A: 1e-7`, `D: 1e-5`, `P: 2e-6` vs recomputed and `1e-12` vs last `Fusion` call, `X` norm in `[0.25, 2.5] g`).
3. **Hidden Regimes, Noise Range & Acceptance Ceilings (`REGIMES`, `compute_shift_metrics`, `MEAN_CEILINGS`, `INDIV_CEILINGS`)**:
   - All 12 regimes use `noise in [0.0028, 0.0040]` (strictly within `[0.0025, 0.0040]`), internal 1–5 sample NaN runs separated by `>= 2` received samples, random-direction disturbances in `[0.08, 0.48] g`, and exact metric definitions (`quiet_mask = env < 0.05` including losses, `active_pair` with both `env > 0.85` and both received, clean-`S` linear interpolation `L` for `H`, `A_SCALES = [0.005, 0.005, 0.3, 0.3, 5.0]`, `-75 dB` floor on `D`) matching every mean and individual ceiling in `CONTRACT.md` without rounding.
