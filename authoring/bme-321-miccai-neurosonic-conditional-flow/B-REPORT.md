# Role B Blind Independent Verifier & Audit Report

Task ID: `bme-321-miccai-neurosonic-conditional-flow` (`T07_NRE`, `neuro-signal`)  
Verdict: **`needs_a_repair`** (Role A `solution/` fails native Harbor 0.28.0 blind verification with `reward = 0.0` due to undocumented scale hardcoding, FISTA divergence, under-convergence on biphasic impulse responses, pause-collapse in drift smoothing, and unclipped `w` output.)

---

## 1. Section 0 Pre-Check (Agent-Visible Files Only)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited strictly prior to designing `tests/` and prior to inspecting `solution/`:

- **Day-1 Anonymity & Zero Provenance Leaks**: PASS. All 10 SHA-256 digests match `PUBLIC-HANDOFF.md`. Zero paper title, individual author, venue, DOI/arXiv/GitHub URL, local username, hostname, shared path, or mirror leaks across `instruction.md`, `task.toml`, and `environment/*`. All `bank.npz` zip member timestamps are `(1980, 1, 1, 0, 0, 0)` with empty comments. Standard upstream MIT organization notice retained in `environment/LICENSE`.
- **Docker & Runtime Hygiene**: PASS. `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` and keeps default root user.
- **Real-BME-Systems Authenticity**: PASS. Genuine upstream conditional flow matching EEG-to-speech architecture (`JointTransformer` in `model.py`, `Transport` ODE flow-matching sampler in `transport.py`, 110k-param pretrained checkpoint `bank.npz` invoked via `bank.render`).
- **Contract Precision (`environment/CONTRACT.md`)**: PASS. Interfaces (`JointTransformer.separate(p)` -> `(w, d)`, `Transport.align(p, w, d)` -> `x`), signal forward physics (`u = h * x`, linear-interpolated warp `w[b,t] = u[b](t-d[t])` with zero endpoints, `(G + d H) w + B nuis + err`, `valid` mask, `sigma`, `vowels`), exact 4096 Hz harmonic synthesis, 256-pt Hann STFT, and all 5 mean/individual ceilings across 12 `N=3072` recordings are unambiguous. Note that `CONTRACT.md` intentionally does **not** restrict `max_omega |H_b(omega)|` or `||G|| / sigma` to a single magic scale (only `w in [-4, 4]` and `sigma > 0`), so any compliant solver—including the reference oracle—must be scale-invariant.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed and frozen completely blind from `CONTRACT.md`:

- `tests/test.sh`: Executable Harbor 0.28.0 verifier entrypoint (`mkdir -p /logs/verifier`, fallback `reward.txt = 0.0` trap, `chmod 700 /tests` to block candidate reads, 2-thread BLAS/OMP/Torch limits).
- `tests/workloads.py`: Deterministic independent phantom generator strictly following `CONTRACT.md` across 4 edge/determinism probes plus 12 full `N=3072` recordings spanning **6 distinct adversarial biomedical/physical regimes** (2 recordings each).
- `tests/metrics.py`: Loads a **pristine** decoder exclusively from verified unmodified prefixes of `model.py` and `transport.py` + verified `bank.py` and `bank.npz` (preventing runtime monkey-patching below `# EDIT BELOW`), independently executes `bank.render(net, x, noise)`, synthesizes exact 4096 Hz waveforms and 256-pt Hann rFFT magnitudes `S(a)`, and evaluates all 5 `CONTRACT.md` error metrics.
- `tests/grade.py`: Executes candidate code sequentially in an isolated unprivileged `nobody` subprocess (`cwd=$TMPDIR`, `PYTHONPATH=/workspace`, read-only `flags.writeable=False` inputs with SHA-256 immutability verification, peak RSS `<= 3072 MiB` check), then scores all **28 mandatory checks across 9 test groups** (`integrity_and_contract`, `interface_invariants`, 6 adversarial physical regimes, and `aggregate_mean_slas`).

### Hidden Test Families (28 Mandatory Checks)

| Family | Checks | What It Verifies |
|---|---:|---|
| `integrity_and_contract` | 6 | Exact SHA-256 of `bank.py` & `bank.npz`; byte-identical prefixes through `# EDIT BELOW` in `model.py` & `transport.py`; AST anti-monkey-patch check on `JointTransformer` & `Transport`. |
| `interface_invariants` | 5 | Isolated `nobody` execution + `@staticmethod` verification; `N=32` minimal boundary probe; `N=128` dropout/silence/extreme-drift (`±0.98`) probe; `A->B->A` determinism & zero cross-record state check (`max_diff <= 1e-12`); peak RSS `<= 3072 MiB`. |
| `rapid_drift_spatial_coupling` | 2 | `rec_00`, `rec_01`: rapid non-monotonic fit drift (`|d*| <= 0.88`, up to 6.5 cycles) with coupled `G + d H` spatial shift. |
| `contact_faults_and_electrode_transients` | 2 | `rec_02`, `rec_03`: 4 dead/intermittent electrodes + 22 dropout bursts, 4× heterogeneous `sigma`, AR(1) noise (`rho=0.42`), and 1.5% large valid-sample electrode pops (`12–30× sigma`). |
| `strong_physiological_interference` | 2 | `rec_04`, `rec_05`: heavy `B @ nuisance` background + blink/EMG transients (`5×` bg, `30×` spikes) with `0.58` leadfield correlation to `G`. |
| `narrow_bandwidth_deconvolution` | 2 | `rec_06`, `rec_07`: dispersive biphasic cortical impulse responses `h` (stronger attenuation & delay on upper bands `b=2,3`) with dense overlapping syllables. |
| `long_pauses_edges_and_articulation_shifts` | 2 | `rec_08`, `rec_09`: shifted articulation `vowels`, frequent 16–30 frame pauses, active edge speech (`t ~ 3.5..N-3.5`), drift crossing pauses. |
| `compound_multi_disturbance` | 2 | `rec_10`, `rec_11`: simultaneous rapid drift, correlated nuisance transients, contact dropouts + valid-sample pops, biphasic dispersive `h`, and edge activity. |
| `aggregate_mean_slas` | 5 | Exact unweighted arithmetic means over all 12 recordings against `CONTRACT.md` ceilings. |

---

## 3. Discrimination Controls Matrix (5 Independent Wrong Controls)

All 5 wrong controls were run inside Docker (`bmebench-b-bme-321-miccai-neurosonic-conditional-flow:verify`, `--cpus=2`, 2-thread caps) against the frozen Role B verifier:

| Control | Reward | Pass / Total | Failed Families | Key Metrics (Mean) | Time |
|---|---:|---:|---|---|---:|
| `nop` (untouched starter) | **0.0** | 8 / 28 | `interface_invariants` (3), all 6 physical regimes (12), `aggregate_mean_slas` (5) | `NotImplementedError` | 2.63s |
| `standalone_bypass` (dummy constant + unrelated script) | **0.0** | 11 / 28 | all 6 physical regimes (12), `aggregate_mean_slas` (5) | `spec=0.802`, `db=4.554`, `diff=1.000`, `hi=0.811`, `drift=0.393` | 48.98s |
| `tamper_bypass` (corrupted prefix + `Transport.generate` monkey-patch) | **0.0** | 9 / 28 | `integrity_and_contract` (2: `prefix_model.py`, `ast_transport.py`), all 6 physical regimes (12), `aggregate_mean_slas` (5) | blocked by pristine integrity gate | 6.24s |
| `decoupled_static` (`d=0`, ignores `B`/`valid`/outliers, `pinv(G)` + ridge) | **0.0** | 11 / 28 | all 6 physical regimes (12), `aggregate_mean_slas` (5) | `spec=2.199`, `db=6.525`, `diff=2.904`, `hi=2.127`, `drift=0.393` | 41.29s |
| `strong_competent_baseline` (bug-free `valid`+`B`-proj+`1/sigma^2` WLS+grid `d`+weighted spline+unwarp+smooth Wiener) | **0.0** | 16 / 28 | 5/6 physical regimes (8/12 recordings), `aggregate_mean_slas` (4/5 axes) | `spec=0.1078` (>0.090), `db=0.6942` (>0.668), `diff=0.2463` (>0.155), `hi=0.1163` (>0.098), `drift=0.0444` | 61.30s |

---

## 4. Native Harbor 0.28.0 Double Baseline & Root-Cause Comparison

Native Harbor 0.28.0 runs (`0` Harbor exceptions):
- **`harbor run ... -a nop`**: `reward = 0.0`, `8/28` checks passed, `3.12s` verify time (`32s` total job), peak RSS `494.25 MiB`.
- **`harbor run ... -a oracle`**: **`reward = 0.0`**, `12/28` checks passed (`6/6` integrity, `5/5` interface invariants, `0/12` recordings passed, `1/5` aggregate mean ceilings passed), `43.09s` verify time (`72s` total job), peak RSS `594.14 MiB`.

### Quantitative Comparison Table (12 Blind `CONTRACT.md` Recordings)

| Metric | Mean / Indiv Ceiling | Exact `(x*, d*)` Floor | Independent Blind Coupled Solver (Role B, no `vowels`) | Role A Current Oracle (`harbor -a oracle`) | Role A Oracle w/ Band-Scale Norm Only (`spatial.inc` unchanged) | Role B `strong_competent_baseline` |
|---|---:|---:|---:|---:|---:|---:|
| `spec_rel_rms` (mean / max) | **0.090 / 0.122** | 0.0273 / 0.0286 | **0.0498 / 0.0569** (+44.6% / +53.3%) | **3.0702 / 3.3525** (FAIL) | 0.0875 / **0.1895** (FAIL rec_06) | **0.1078 / 0.1508** (FAIL) |
| `log_spec_db_rms` (mean / max) | **0.668 / 0.750** | 0.4559 / 0.5354 | **0.5389 / 0.5903** (+19.3% / +21.3%) | **8.4405 / 8.8341** (FAIL) | 0.5824 / **0.9132** (FAIL rec_06) | **0.6942 / 0.9180** (FAIL) |
| `diff_rel_rms` (mean / max) | **0.155 / 0.229** | 0.0373 / 0.0383 | **0.1449 / 0.1733** (+6.5% / +24.3%) | **6.4515 / 6.8227** (FAIL) | 0.1504 / 0.2014 | **0.2463 / 0.2995** (FAIL) |
| `hi_band_rel_rms` (mean / max) | **0.098 / 0.137** | 0.0283 / 0.0296 | **0.0567 / 0.0679** (+42.1% / +50.4%) | **3.2648 / 3.6372** (FAIL) | 0.0890 / **0.1735** (FAIL rec_06) | **0.1163 / 0.1579** (FAIL) |
| `drift_rmse` (mean / max) | **0.080 / 0.130** | 0.0000 / 0.0000 | **0.0173 / 0.0220** (+78.3% / +83.1%) | 0.0792 / **0.1466** (FAIL rec_05, rec_09) | 0.0792 / **0.1466** (FAIL rec_05, rec_09) | 0.0444 / 0.0927 |

---

## 5. Exact Defects Requiring Role A Repair (All Fixable in One Pass)

All 12 blind test recordings strictly satisfy every equation and range in `CONTRACT.md` (with `|w| <= 3.5` cleanly inside `[-4, 4]`, `d* in [-0.92, 0.92]`, `x in [0, 1.3]`, and an independent blind solver passes 12/12 recordings without even using `vowels`). Role A's `solution/` failed due to **4 concrete brittleness/overfitting defects**:

1. **`ORACLE_HARDCODED_FISTA_STEP_SIZE` (`solution/temporal.inc`, lines 19–23, 69–79, 113)**:
   - `prev, x = x, (y - .59 * grad).clip(0, 1.3)` hardcodes a fixed gradient step size `0.59`, which diverges violently whenever `max_omega |H_b(omega)|^2 > 1 / 0.59 ≈ 1.69`. `CONTRACT.md` imposes no norm/gain constraint on `h` (only `w in [-4, 4]`). On valid physiological biphasic kernels (`||h[b]||_2 ~ 1.2–1.5`, `max_omega |H_b(omega)| ~ 1.9–2.7`), FISTA blows up (`spec_rel_rms = 3.070`, `diff_rel_rms = 6.451`). Regularization weights (`.042*lap`, `.013*y`, `.008`), Gauss-Newton damping (`penalty=.015/.002`, `pr=.002`), and residual fallback `(alpha - .16)*5` are likewise unscaled with respect to `||h[b]||`.
   - **Required fix**: Rescale `(h[b], w[b])` per band by `scale_b = max_omega |H_b(omega)|` (or compute exact per-band Lipschitz step `1 / L_b` and normalize regularizers/fallback thresholds by `scale_b`).

2. **`ORACLE_UNDERCONVERGED_FISTA_ON_BIPHASIC_H` (`solution/temporal.inc`, lines 19–24, 111–115)**:
   - Even after band-wise normalization of `(h, w)`, running only 30 FISTA iterations (`for it in range(30)`) fails to converge on valid dispersive biphasic impulse responses with attenuated DC (`rec_06`: `H(0)=0.52`, `H_max=2.53`), causing missed peaks (`find_peaks(..., height=.39)`) and poor residual fallback (`rec_06`: `spec=0.1591 > 0.122`, `db=0.7976 > 0.750`, `hi=0.1393 > 0.137`).
   - **Required fix**: Increase FISTA iterations (e.g., 120–220 iterations with exact per-band Lipschitz step; costs `< 1.5s` total across 12 recordings) and ensure Gauss-Newton + fallback are robust to biphasic kernels and overlapping syllables.

3. **`ORACLE_HARDCODED_RIDGE_AND_PAUSE_COLLAPSE` (`solution/spatial.inc`, lines 19–37)**:
   - `spatial.inc` hardcodes unnormalized ridge `[7]*4 + [22]*4 + [.1]*3` and `[4]*4 + [.05]*3` (assuming a fixed undocumented `||G||^2 / sigma^2` scale), uses a narrow fixed `gaussian_filter1d(x.sum(0), 5.1)` with `+ .1` shrinkage toward zero (`pool(power * d + ...) / (pool(power) + .1)`), and runs only one Gauss-Newton drift pass. Under valid 16–30 frame pauses (`rec_08`, `rec_09`) and correlated physiological nuisance (`rec_05`), this drags `d -> 0` inside pauses and fails `drift_rmse` individual ceiling `0.130` (`rec_05: 0.1350`, `rec_09: 0.1466`) with only `+0.96%` mean headroom (`0.07923` vs `0.080`).
   - **Required fix**: Scale ridge relative to `diag(at @ a)` (e.g., `1e-6` relative regularization), replace the 5.1-frame zero-pull Gaussian with Fisher-weighted curvature spline smoothing `(diag(power) + lam * D2^T D2) d = power * d_raw` (which interpolates smoothly across pauses without zero-bias), and iterate 2–3 Gauss-Newton/IRLS passes.

4. **`ORACLE_UNCLIPPED_W_BOUND` (`solution/spatial.inc`, line 38)**:
   - Line 38 returns `z[:4], d` without clipping `w` to the mandatory inclusive contract bound `[-4.0, 4.0]`.
   - **Required fix**: Return `np.clip(z[:4], -4.0, 4.0).astype(np.float64), d.astype(np.float64)`.

### Reproducible Counterexample

Running native Harbor 0.28.0 on the frozen Role B verifier reproduces all 4 defects deterministically:
```bash
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  harbor run -e docker -p /data/shared/benchmarks/bme-bench/tasks/bme-321-miccai-neurosonic-conditional-flow \
  -a oracle --jobs-dir /data/shared/benchmarks/bme-bench/synth/b-verify-jobs --job-name bme-321-miccai-neurosonic-conditional-flow-oracle
```
Specific counterexample recordings in `tasks/bme-321-miccai-neurosonic-conditional-flow/tests/workloads.py`:
- `rec_00..rec_11`: `max_omega |H_b(omega)| in [1.91, 2.71]`, `|w| <= 3.5` -> triggers Defect 1 (`spec_rel_rms = 3.070`).
- `rec_06` (`narrow_bandwidth_deconvolution`): biphasic `h` with `H(0)=0.52`, `H_max=2.53` -> triggers Defect 2 even after normalizing `h` (`spec_rel_rms = 0.1591 > 0.122`).
- `rec_05` (`strong_physiological_interference`) & `rec_09` (`long_pauses_edges_and_articulation_shifts`): triggers Defect 3 (`drift_rmse = 0.1350` and `0.1466 > 0.130`).
