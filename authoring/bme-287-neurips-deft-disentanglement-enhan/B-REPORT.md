# Role B Blind Independent Grader & Verification Report (Round 2)

**Task ID:** `bme-287-neurips-deft-disentanglement-enhan` (Theme `T01_BSP`, Stack `neuro-signal`)  
**Verdict:** `needs_a_repair` (1 genuine oracle fault-detection defect in `solution/estimator.py:124` caught on `CONTRACT.md`-compliant constant+step replacement artifacts; all 7 wrong controls fail `0.0`, and a 1-line pilot-presence fix turns the oracle from `41/45 (0.0)` to `45/45 (1.0)` on the exact same frozen hidden verifier).

---

## 1. Blind Pre-Check & Authenticity Audit

Performed strictly on agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to reading `solution/` or authoring records:

- **SHA-256 Integrity:** All 7 public files match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Provenance Scan:** Zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, and `environment/**`.
- **Docker Hygiene:** `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity:** Confirmed authentic. The task embeds the real upstream PyTorch `GaussianInferenceLayer` and 4-layer `GaussianBranchDisentangler` (`static -> dynamic -> static -> dynamic`) with a fixed `decode()` deployment path, coupled to a full 16-electrode EEG forward model (`diag(g) L (sum_b f_b exp(s_b t_w) [F, N + F H_w] X_b + P) + 1 q + U + E`) with Hadamard pilot telemetry, conductive bridging, posture-dependent artifact leakage, private equalizer tilt, cohort frequency response, common pickup, bursts, and replacement faults.
- **Contract Clarity:** `CONTRACT.md` is unambiguous and internally consistent. No undocumented tie-breaks or contradictions found.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Built completely from scratch from `CONTRACT.md` without reading `solution/` or earlier verifier files:

| File | SHA-256 | Role |
|---|---|---|
| `tests/test.sh` | `8f5f2592375e4006102adfaf33e931c38b40040f114cf700b40b5cee64db817d` | Harbor entrypoint, `trap cleanup EXIT`, thread caps, `/tests` `0700` guard, crash-safe JSON/reward output |
| `tests/run_verifier.py` | `e910ac1a885b881b65f88dd5b55ceaaa2f9f31119223c9b17176a97ce33216b9` | Main orchestrator: prefix byte-check, workspace snapshot invariance, 12-cohort streaming evaluation, replay, RSS/time budgets, exact float64 pooled + worst-of-3 regime scoring |
| `tests/generator.py` | `5f6b7c9ac767c9323d2fe881558a5717f21ab6fe9bb61d87a95b13e1b707a1b9` | Deterministic vectorized forward-model phantom generator (4 regimes × 3 cohorts = 12 cohorts, 96 cal + 512 query per cohort) strictly obeying all `CONTRACT.md` physics and bounds |
| `tests/worker.py` | `4b036192b14f108f24f4f98d1d21797f462c3b146f2a53496444248c7189866c` | Isolated candidate worker (dropped to `nobody` when `/workspace` is world-readable), single import, read-only C-order `float32` inputs, `torch.no_grad()`, stdout silence capture, `ru_maxrss` sampling |
| `tests/decoder.py` | `332233fe48a0ca33f10dc3e9301745f7953cbd65b232efef8349b08acfa70bc4` | Separate isolated subprocess executing `GaussianBranchDisentangler(6, num_transition_components=2, remove_gate_init=6).eval().decode(...)` with `torch.manual_seed(0)` from unmodified `fixed_model.py` (defeats editable-tail monkey-patching) |
| `tests/fixed_model.py` | `1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1` | Exact 11,656-byte immutable prefix of `environment/model.py` up to and including `    # BEGIN EDITABLE\n` |

### 8 Hidden Verification Families (45 Mandatory Checks)

1. `integrity_and_contract` (6 checks): exact 11,656-byte prefix SHA-256 check, import & call stdout silence, interface shapes/dtypes/finiteness/ranges (`grid in [-5,5]`, `prior in [-2,2]`, `logp in [-7,7]`), decoded physical hard bounds (`|C_hat|<=4`, `|S_hat|<=2`, `|Z_hat|<=4` in float64), workspace path/size/mtime invariance.
2. `determinism_and_replay` (3 checks): Cohort 12 replayed as the first call in a fresh worker process (`max_abs_diff <= 1e-5` across all 3 arrays, silence, workspace invariance).
3. `resource_and_budget` (6 checks): Worker 1 & 2 import `<= 30s`, per-request timeout `<= min(70s, max(5s, remaining))`, total 12-cohort prepare `<= 240s`, replay `<= 70s`, combined peak RSS `verifier_rss + max(worker_rss) <= 3072 MiB`.
4. `pooled_global_sla` (6 checks): pooled scalar RMS across all 12 cohorts (6,144 query trials) on all 6 axes.
5. `regime_wet` (6 checks): worst-of-3 cohort RMS under heavy conductive bridging (4–6 disjoint adjacent pairs, `h in [0.20, 0.36]`, bridge topology switch in `w=4..12`, gain jumps).
6. `regime_motion` (6 checks): worst-of-3 cohort RMS under severe contact instability (clustered/persistent replacement faults up to 6/window across constant, constant+step, broadband, and drift+broadband artifacts; high-rate isolated bursts `U` up to 22 µV; larger gain drift/jitter/common gain steps).
7. `regime_overlap` (6 checks): worst-of-3 cohort RMS under strongly overlapping ocular/muscle lead fields (`cos_max in [0.54, 0.82]`), dual-band interference bursts, and strong posture jumps `H_w`.
8. `regime_rapid` (6 checks): worst-of-3 cohort RMS under signed dipolar cortical fields with strong negative return lobes, short transient unilateral/single-band responses, and lower resting signal levels `S`.

---

## 3. Defect Report (`needs_a_repair`): Genuine Oracle Fault-Detection Bug in `solution/estimator.py`

### Reproducible Counterexample & Root Cause

`CONTRACT.md` (Instrument model, bullet 8) explicitly specifies:
> *"Up to six electrode rows per window can instead be replaced completely by a constant or broadband artifact with optional step. Replacement artifacts may cluster or persist across windows and erase the test waveform. There is no fault mask."*

In `tasks/bme-287-neurips-deft-disentanglement-enhan/solution/estimator.py` lines 122–124:
```python
power = np.mean(abs(spec[...,54:98])**2,-1)/2
noise = max(np.median(power),1.e-5)
good = (power>.1*noise)&(power<3*noise)
```

When a replacement fault is a **pure constant + step artifact** (`Y[e, :j0] = c0`, `Y[e, j0:] = c0 + step` with `|step| in [25, 110] µV`, `j0 in [15, 184]`, zero white noise, test waveform `P` completely erased), its $1/f$ step Fourier energy in bins `54..98 Hz` lands inside `(0.1 * noise, 3.0 * noise)` **39.1% of the time** (measured over 1,000 random draws against `sigma_E = 1.85 µV`, where clean median `power = 0.01714`, acceptance window `[0.00171, 0.05143]`, and constant+step median `power = 0.06985`).

Because `solution/estimator.py` checks **only** high-frequency `54..98 Hz` power and **never verifies whether the pilot test waveform `P` was erased**, it misclassifies 39.1% of valid constant+step replacement faults as healthy contacts. In `regime_motion` (where replacement faults are frequent), those missed faults corrupt the spatial unmixing and cause native Harbor `oracle` to fail **4/6 `regime_motion` ceilings** (`reward = 0.0`, `41/45` pass), while passing 100% of integrity, resource, replay, Pooled, Wet, Overlap, and Rapid checks!

### Verification of 1-Line Fix (`diag_fix1_oracle`)

Adding a single pilot-presence guard at `solution/estimator.py:124` (checking that pilot energy is present on the contact rather than erased, e.g. `own_p = (pilot * (2.25*code)[None,None]).sum(-1) / (2.25**2); good = (power>.1*noise)&(power<3*noise)&(own_p>0.18)` — or even stronger, checking the total 5-code pilot norm `||pilot @ code_5.T||_2 / 2.25 > 0.20` and small unused-Hadamard-row 5..7 residual so even worst-case `g=exp(-1), h=0.36` contacts remain safely above threshold while every constant+step and broadband replacement fault is rejected) immediately resolves all 4 `regime_motion` failures on the exact same frozen hidden verifier:
- `harbor_oracle` (unmodified): **`41/45` pass (`reward = 0.0`)** — fails 4 `regime_motion` metrics by `-6.1%` to `-11.3%`.
- `diag_fix1_oracle` (+1-line pilot check): **`45/45` pass (`reward = 1.0`)** — `regime_motion` improves from `-11.3%` to `+10.6%..+38.1%` headroom!

*(Note: Role B did NOT edit `tasks/.../solution/estimator.py`; `diag_fix1_oracle` was evaluated strictly as a private diagnostic control in `authoring/.../b-controls/r2/`.)*

---

## 4. Discrimination Control Matrix & Harbor Double Baseline

All runs below were executed on the exact same frozen `tests/` directory (`tests/generator.py` sha256 `5f6b7c9a...`), with `cpus=2` and thread caps `2`:

| Candidate | Mode | Reward | Checks | Failed Families | Prepare (s) | Wall (s) | Combined RSS (MiB) |
|---|---|---:|---:|---|---:|---:|---:|
| **`harbor_oracle` (unmodified `solution/`)** | Native Harbor 0.28.0 (`0` exc) | **0.0** | 41/45 | 1 (`regime_motion`: 4/6 fail) | 15.11 | 114.07 | 1404.5 |
| `diag_fix1_oracle` (1-line pilot-check fix) | Diagnostic replay | **1.0** | 45/45 | 0 (all pass) | 16.80 | 144.53 | 1405.2 |
| **`harbor_nop` (Control 1: untouched starter)** | Native Harbor 0.28.0 (`0` exc) | **0.0** | 20/45 | 5 (all 5 SLA families) | 0.73 | 54.73 | 920.4 |
| `ctrl2_bypass` (Control 2a: editable-tail `decode()` monkey-patch) | Independent Docker | **0.0** | 15/45 | 5 (all 5 SLA families; isolated decoder unaffected) | 0.77 | 55.99 | 917.8 |
| `ctrl2b_prefix_tamper` (Control 2b: 1-byte frozen prefix edit) | Independent Docker | **0.0** | 1/45 | 8 (caught by `model_prefix_byte_check`) | 0.00 | 0.00 | 34.9 |
| `ctrl3_decoupled` (Control 3: own-code gain + nominal `[F,N,1]` + `f_b`, no `L/U/H_w/t_w`) | Independent Docker | **0.0** | 15/45 | 5 (all 30/30 SLA metrics fail) | 5.42 | 60.27 | 920.5 |
| `ctrl4_strong_competent` (Control 4a: Role B full pilot/L/g/IRLS-U/f_b + constant-H + median-tilt) | Independent Docker | **0.0** | 15/45 | 5 (all 30/30 SLA metrics fail) | 120.95 | 206.29 | 922.8 |
| `ctrl4b_a_strong` (Control 4b: Role A `strong_competent_baseline`) | Independent Docker | **0.0** | 19/45 | 5 (26/30 SLA metrics fail) | 17.46 | 155.59 | 1404.6 |
| `ctrl5_r1_winner` (Control 5: archived Round 1 winning strategy `VXheFAb`) | Independent Docker | **0.0** | 15/45 | 5 (all 30/30 SLA metrics fail) | 77.32 | 139.72 | 1179.5 |

- **Timeout headroom:** Native Harbor `oracle` verified in `114.07 s` against `verifier.timeout_sec = 600.0 s` (**5.26×** headroom, exceeding the `>= 4×` requirement).
- **Replay determinism:** Both `harbor_oracle` (`0.84 s`) and `diag_fix1_oracle` (`1.07 s`) achieved `max_abs_diff = 0.0 <= 1e-5` on fresh-worker Cohort 12 replay.
- **Wrong controls failed:** **7/7** wrong controls (including both strong baselines and the archived Round 1 winner) failed `0.0` across all 5 SLA families!

---

## 5. Complete 30-Metric Table (Oracle vs 1-Line Fix vs Strong Baselines vs R1 Winner)

| Scope & Axis | Ceiling | `harbor_oracle` (margin) | `diag_fix1_oracle` (margin) | `ctrl4b_a_strong` | `ctrl4_strong_competent` | `ctrl5_r1_winner` |
|---|---:|---:|---:|---:|---:|---:|
| `pooled_suppression` | 0.1337 | 0.1263 (+5.5%) | 0.1071 (+19.9%) | 0.2019 (FAIL) | 0.2670 (FAIL) | 0.3525 (FAIL) |
| `pooled_subject` | 0.0306 | 0.0245 (+20.0%) | 0.0214 (+30.1%) | 0.0311 (FAIL) | 0.1025 (FAIL) | 0.1387 (FAIL) |
| `pooled_change` | 0.0632 | 0.0551 (+12.8%) | 0.0512 (+18.9%) | 0.0723 (FAIL) | 0.1577 (FAIL) | 0.1311 (FAIL) |
| `pooled_lateralization` | 0.0945 | 0.0870 (+8.0%) | 0.0783 (+17.2%) | 0.1193 (FAIL) | 0.2121 (FAIL) | 0.2021 (FAIL) |
| `pooled_reconstruction` | 0.0598 | 0.0584 (+2.4%) | 0.0520 (+13.0%) | 0.0811 (FAIL) | 0.1499 (FAIL) | 0.1896 (FAIL) |
| `pooled_quiet` | 0.0510 | 0.0500 (+2.0%) | 0.0464 (+9.0%) | 0.0651 (FAIL) | 0.1469 (FAIL) | 0.1066 (FAIL) |
| `wet_suppression` | 0.1295 | 0.1016 (+21.6%) | 0.0993 (+23.3%) | 0.1606 (FAIL) | 0.2102 (FAIL) | 0.3219 (FAIL) |
| `wet_subject` | 0.0334 | 0.0225 (+32.5%) | 0.0223 (+33.2%) | 0.0270 (pass) | 0.0725 (FAIL) | 0.1067 (FAIL) |
| `wet_change` | 0.0636 | 0.0477 (+25.0%) | 0.0471 (+25.9%) | 0.0623 (pass) | 0.1276 (FAIL) | 0.1207 (FAIL) |
| `wet_lateralization` | 0.1003 | 0.0742 (+26.0%) | 0.0727 (+27.5%) | 0.1007 (FAIL) | 0.1830 (FAIL) | 0.1836 (FAIL) |
| `wet_reconstruction` | 0.0637 | 0.0535 (+16.0%) | 0.0529 (+17.0%) | 0.0730 (FAIL) | 0.1180 (FAIL) | 0.1596 (FAIL) |
| `wet_quiet` | 0.0546 | 0.0468 (+14.3%) | 0.0465 (+14.8%) | 0.0611 (FAIL) | 0.1188 (FAIL) | 0.1008 (FAIL) |
| `motion_suppression` | 0.1532 | **0.1688 (-10.2% FAIL)** | 0.1173 (+23.4%) | 0.2346 (FAIL) | 0.3543 (FAIL) | 0.3130 (FAIL) |
| `motion_subject` | 0.0394 | 0.0333 (+15.4%) | 0.0244 (+38.1%) | 0.0454 (FAIL) | 0.1308 (FAIL) | 0.1117 (FAIL) |
| `motion_change` | 0.0664 | 0.0646 (+2.8%) | 0.0520 (+21.7%) | 0.0770 (FAIL) | 0.2036 (FAIL) | 0.1207 (FAIL) |
| `motion_lateralization` | 0.1057 | **0.1122 (-6.1% FAIL)** | 0.0863 (+18.4%) | 0.1388 (FAIL) | 0.2520 (FAIL) | 0.1848 (FAIL) |
| `motion_reconstruction` | 0.0707 | **0.0787 (-11.2% FAIL)** | 0.0596 (+15.7%) | 0.1027 (FAIL) | 0.1979 (FAIL) | 0.1626 (FAIL) |
| `motion_quiet` | 0.0568 | **0.0632 (-11.3% FAIL)** | 0.0508 (+10.6%) | 0.0790 (FAIL) | 0.1909 (FAIL) | 0.1013 (FAIL) |
| `overlap_suppression` | 0.1320 | 0.1008 (+23.6%) | 0.0988 (+25.2%) | 0.1898 (FAIL) | 0.2484 (FAIL) | 0.4240 (FAIL) |
| `overlap_subject` | 0.0311 | 0.0216 (+30.5%) | 0.0215 (+30.8%) | 0.0292 (pass) | 0.1194 (FAIL) | 0.1933 (FAIL) |
| `overlap_change` | 0.0614 | 0.0468 (+23.7%) | 0.0462 (+24.7%) | 0.0655 (FAIL) | 0.1477 (FAIL) | 0.1481 (FAIL) |
| `overlap_lateralization` | 0.0962 | 0.0737 (+23.4%) | 0.0723 (+24.9%) | 0.1148 (FAIL) | 0.2150 (FAIL) | 0.2486 (FAIL) |
| `overlap_reconstruction` | 0.0607 | 0.0531 (+12.6%) | 0.0524 (+13.7%) | 0.0792 (FAIL) | 0.1557 (FAIL) | 0.2508 (FAIL) |
| `overlap_quiet` | 0.0496 | 0.0452 (+8.9%) | 0.0451 (+9.1%) | 0.0645 (FAIL) | 0.1426 (FAIL) | 0.1236 (FAIL) |
| `rapid_suppression` | 0.1693 | 0.1328 (+21.6%) | 0.1280 (+24.4%) | 0.2353 (FAIL) | 0.2477 (FAIL) | 0.3869 (FAIL) |
| `rapid_subject` | 0.0270 | 0.0199 (+26.1%) | 0.0197 (+27.0%) | 0.0265 (pass) | 0.0938 (FAIL) | 0.1481 (FAIL) |
| `rapid_change` | 0.0741 | 0.0622 (+16.0%) | 0.0614 (+17.1%) | 0.0848 (FAIL) | 0.1541 (FAIL) | 0.1408 (FAIL) |
| `rapid_lateralization` | 0.1018 | 0.0872 (+14.3%) | 0.0863 (+15.2%) | 0.1254 (FAIL) | 0.2092 (FAIL) | 0.2025 (FAIL) |
| `rapid_reconstruction` | 0.0574 | 0.0507 (+11.7%) | 0.0499 (+13.0%) | 0.0725 (FAIL) | 0.1265 (FAIL) | 0.1888 (FAIL) |
| `rapid_quiet` | 0.0545 | 0.0472 (+13.4%) | 0.0469 (+13.9%) | 0.0610 (FAIL) | 0.1407 (FAIL) | 0.1095 (FAIL) |

---

## 6. Action Required from Role A (One-Pass Resolution)

Update `tasks/bme-287-neurips-deft-disentanglement-enhan/solution/estimator.py` around line 124 so contact fault detection checks **both** high-frequency noise power (`54..98 Hz`) **and** pilot test waveform presence (e.g. own-code or 5-code pilot energy and/or unused Hadamard row residual, per `CONTRACT.md`: *"and erase the test waveform"*). No changes to `CONTRACT.md`, `environment/`, or `task.toml` are needed. Once patched, Role A's `solution/` will pass `1.0` cleanly on both Role A's suites and Role B's independent hidden verifier.
