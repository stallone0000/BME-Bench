# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-191-miccai-wavedit-distribution-aware`)

**Verdict**: **APPROVED (`ready_for_luna`)**
**Audit Score**: **96 / 100**
**Defects**: None (`0` blocking or minor defects)

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Grounding

| Requirement | Evidence Verified | Status |
|---|---|---|
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (MICCAI 2026, arXiv:2606.08670v2, *WaveDiT: Distribution-Aware Wavelet Flow Matching for Efficient 3D Brain MRI Synthesis*) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | `paper.txt` = `30,923` bytes (verified readable full text); `paper.pdf` = `3,585,381` bytes (`PDF document, version 1.7`, 11 pages) | PASS |
| `PROVENANCE.md` Paper-to-Repo Mapping | Explicitly maps §2.1/Table 1, §2.2/Fig. 1/Eq. (1), §2.3/Fig. 1, §2.4, and §3–§4/Tables 2–3 to `wavedit/wavelets/haar.py`, `wavedit/models/wavelet_flow_matching.py`, `wavedit/models/uncertainty.py`, `wavedit/models/backbone.py`, `wavedit/models/hdit/transformer.py`, and `wavedit/models/sampling.py` | PASS |
| Exact `upstream-repo/` `head_sha` | `git -C upstream-repo rev-parse HEAD` = `7d53f580cb98cbbbc52d8b3e2d1f92817c7ca196` (exact match to `seed_spec.json` and `PROVENANCE.md`) | PASS |
| Substantive source-code integration on critical path | `environment/haar.py` (verbatim `_DWTFunction3D`, `_IDWTFunction3D`, `_build_band_matrices`, `DWT3D`, `IDWT3D` adapted to float64 without `pywt`), `environment/flow.py` (`_augment_with_energy`, `_split_wavelet_coeffs`, `VolumeFlow.sample`), `environment/objective.py` (`_weighted_velocity_loss`), and `environment/sampling.py` (uniform Heun with final Euler step) are directly derived from `upstream-repo/`. `tests/verify_suite.py` enforces exact SHA-256 digests on `flow.py` and `haar.py` and executes all candidate tests through `VolumeFlow.sample` and `dwt_3d`/`idwt_3d`. Role B proved `control2_standalone_bypass = 0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible files (`instruction.md`, `environment/**`)**: Automated case-insensitive regex scan across `tasks/bme-191-miccai-wavedit-distribution-aware/` confirmed **zero** occurrences of paper title, authors (`Danese`, `Lombardi`, `Fasano`, `Attimonelli`, `Di Noia`), venue (`MICCAI`), project name (`WaveDiT`), DOI, arXiv/bioRxiv ID (`2606.08670`), or GitHub/GitLab/upstream URLs (`sisinflab`, `pfriedri`, `crowsonkb`, `wdm-3d`, `k-diffusion`).
- **Hidden test license (`tests/LICENSE`)**: Outside the Docker build context (`Dockerfile` copies only `*.py CONTRACT.md /workspace/`). Retains the collective MIT copyright notice (`Copyright (c) 2026 The WaveDiT Authors`) with zero personal names, URLs, or internal metadata.
- **Zero local/infra/mirror leaks across entire task directory**: Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T03_MIC"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**: Executes genuine 3D separable orthonormal Haar wavelet analysis/synthesis (`DWT3D`/`IDWT3D`) coupled with budgeted conditional probability-flow ODE integration and heteroscedastic Gaussian negative log-score spatial risk tracking over 12 3D skull-stripped T1 brain phantoms across 6 anatomical/acquisition regimes (nominal adult T1, fine cortical microstructure/stiff HF bands, focal lesion/edema + midline shift, anisotropic thick-slice/sagittal acquisitions, low-SNR heteroscedastic volumes, and high-res multiscale volumes up to axis length `48`). Not an offline JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized ARM64 base image `bmebench-base-imaging-gpu:arm64` (verified locally: `arm64`), keeps default `root` user, and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline, deterministically in float64 CPU mode (`gpus = 0`, appropriately omitting `docker-compose.yaml`), staying at `532.02 MiB` peak RSS (`<= 3072 MiB` / 3 GiB RAM+VRAM budget) and `17.002s` verifier wall time (`35.3x` below the `600s` timeout).
- **Clean Oracle (`solution/solve.sh`)**: Modifies `objective.py` to return the unreduced spatial loss field and writes a self-contained 50-line float64 integrator in `sampling.py` (deferred 5-node polynomial moment quadrature in the moving standardized atlas frame on a two-segment log-stretched grid). Zero `/tests/` reads, zero case tables, zero cheating.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Zero Recipe Leakage & 100% Fair Derivability**: `CONTRACT.md` defines the exact coordinate system, 3D Haar subband order, partial-volume Gaussian-mixture physics, `probe(t, x)` and `weighted_velocity_loss` APIs/tolerances, physical bounds, and 4-axis RMS evaluation formulas/ceilings without leaking the moving-frame / $\eta$-measure coordinate transform, log-mesh spacing, or multistep/deferred quadrature scheme.
- **Oracle Headroom & Independent Blind Solvability**:
  - Harbor oracle achieves `61.9%`–`88.4%` mean headroom and `50.5%`–`91.4%` individual headroom across all 4 continuous axes (far above the `>= 15%` fairness bar).
  - Role B's independent blind solver (`blind_positive_etd_abm4`, using 4th-order ABM4 in exact $d\eta$ measure with cubic risk quadrature, built strictly from `CONTRACT.md`) independently passes `22/22` (`reward = 1.0`).
- **Control Discrimination Verified Against `b-controls/*.results.json`**:
  - `control1_nop`: `reward = 0.0` (`1/2`, failed `integrity_and_antibypass`).
  - `control2_standalone_bypass`: `reward = 0.0` (`6/22`, failed 7 families).
  - `control3_decoupled_uniform_heun`: `reward = 0.0` (`6/22`, failed 7 families).
  - `control4_strong_baseline_u_rk4` (log-stretched 8-step RK4 in normalized $u(t)$ + Simpson risk, 32 calls): `reward = 0.0` (`7/22`, failed 7 families; tissue `5.932e-5`, detail `1.370e-3`, mid `1.131e-3`).
  - `control5_strong_baseline_u_abm4` (32-call 4th-order ABM4 in $u(t)$ on log-stretched $\tau$ + cubic risk): `reward = 0.0` (`10/22`, failed 6 families; tissue `1.119e-5`, detail `7.697e-5`, mid `1.987e-5`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

Both native Harbor 0.28.0 receipts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` were directly inspected and confirmed consistent (identical `task_checksum: bb3a915bf159e5c511e6b58a550bb0fe69968d465b194e326c8ef683c898ce46`; all task file mtimes predate the Harbor runs):

- **Oracle (`bme-191-miccai-wavedit-distribution-aware-oracle`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `n_errored_trials: 0`
  - `verifier/results.json`: `22 / 22` passed across all 9 families (`elapsed_sec = 17.002`, `peak_rss_mib = 532.02`, `torch_num_threads = 2`)
  - Mean errors: tissue `2.770e-7` (`88.4%` headroom), detail `2.304e-5` (`61.9%` headroom), intermediate `1.889e-6` (`79.2%` headroom), risk `4.078e-4` (`75.6%` headroom)
- **Nop (`bme-191-miccai-wavedit-distribution-aware-nop`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `n_errored_trials: 0`
  - `verifier/results.json`: `1 / 2` passed (`file_integrity_and_modifications` failed as expected, `elapsed_sec = 0.011`)

---

## 6. Direct Ground-Truth Spot-Checks (`tests/verify_suite.py` vs `CONTRACT.md`)

1. **3D Haar Transform Axis & Channel Order**: Verified matrix contractions in `environment/haar.py` (`low_0`/`high_0` on $H$, `low_1`/`high_1` on $W$, `low_2`/`high_2` on $D$ after transpose) yield exact subband order `(LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH)` in `(D, H, W)` order, matching `CONTRACT.md` and `upstream-repo/wavedit/wavelets/haar.py`.
2. **Exact Conditional Velocity & Physical Displacement Bound**: Algebraically verified that for $X_t = (1-t)\epsilon_0 + t(\mu + \sigma\delta + \sigma\epsilon_1)$ with $s(t)^2 = (1-t)^2 + (t\sigma)^2$, $E[X_1 - X_0 \mid X_t = x] = v_{\text{nom}} + \frac{(1-t)\sigma}{s^2}\delta$ and $du/dt = \bar{\delta}\, d\eta/dt$ with $\eta(t) = t\sigma/s(t) \in [0,1]$, proving $|u(t) - z_0| \le 3$ and $\int_0^1 \text{density}\,dt \ge -5$ are exact physical invariants of the hidden `raw_field` (and free of division-by-zero singularities at $t=1$).
3. **`objective.weighted_velocity_loss` Pointwise Tolerance & Corner Cases**: Confirmed `tests/verify_suite.py` checks `0.5 * (exp(-s) * (v - mu)^2 + s)` against `1e-10 + 1e-10 * |expected|` on every call and directly tests non-contiguous strided inputs, `s in [-10, 10]`, the `-5.0` negative floor corner, immutability, and stdout silence.
4. **4-Axis Evaluation Metrics, Masks & Ties**: Confirmed `compute_metrics`, `MEAN_CEILINGS`, `INDIV_CEILINGS`, strict foreground mask `atlas > 0.12`, channels `1:8` scaling by `sigma[:, 1:]`, intermediate scaling by `sqrt(0.01 + (0.9*sigma)^2)`, risk scaling by `1 + |A|`, unweighted 12-volume mean, 288-eval float64 reference, and `<=` tie semantics all match `CONTRACT.md` verbatim.
