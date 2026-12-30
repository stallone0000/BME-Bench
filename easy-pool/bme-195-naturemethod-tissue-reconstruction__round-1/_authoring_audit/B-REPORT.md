# Role B Independent Blind Verification Report — `bme-195-naturemethod-tissue-reconstruction`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict blind independence**: The entire hidden verifier (`tests/test.sh`, `tests/verify_suite.py`, `tests/worker.py`, `tests/hidden_regimes.py`, `tests/limits.py`) was independently designed, mathematically calibrated (using an independent MAP solver built solely from `CONTRACT.md`), and written **without reading `tasks/bme-195-naturemethod-tissue-reconstruction/solution/`**.
- **Public corpus & Day-1 anonymity check**:
  - Verified SHA-256 of all 10 public files against `PUBLIC-HANDOFF.md` — 100% exact match.
  - Scanned `instruction.md`, `task.toml`, and `environment/**` for paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, storage paths, and mirror URLs — **zero leaks**.
  - Verified `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets CPU thread hygiene env vars, and copies only `models/`, `CONTRACT.md`, and `smoke.py`.
  - Upstream MIT notice is retained solely in verifier-only `tests/LICENSE`.
- **Real-BME-Systems authenticity**: Confirmed authentic closed-loop spatial tissue reconstruction wired directly through the upstream PyTorch reverse-diffusion sampler (`models/sampling.py`: `NoiseModel`, `iterate_sampling`, `remove_mean_with_mask`), fixed 8-step closed-loop inference engine (`models/engine.py`: `Section`, `inputs`), section encoder (`models/self_attention.py`: `SelfAttention`), and coordinate denoiser (`models/model.py`: `Model`), evaluated on real 2D biological tissue geometry (`tests/geometry.csv`, 3,780 nuclei across 22 cell types).
- **Contract audit**: All generative equations, precision/tie-break rules, evaluation ceilings, and interface/replay tolerances in `environment/CONTRACT.md` are unambiguous, consistent, and physically well-posed.

## 2. Independent Hidden Verifier Design (`tasks/bme-195-naturemethod-tissue-reconstruction/tests/`)
- **Harbor 0.28.0 main-container execution**: `tests/test.sh` runs `/tests/verify_suite.py` inside the `main` container with `mkdir -p /logs/verifier`, `trap cleanup EXIT`, crash/timeout protection (`timeout 575`), and zero network dependence.
- **Process isolation & anti-bypass (`tests/worker.py` + `tests/verify_suite.py`)**:
  - Verifies exact SHA-256 hashes of immutable starter files (`models/__init__.py`, `models/sampling.py`, `models/engine.py`) and confirms both `models/self_attention.py` and `models/model.py` differ from their starter templates.
  - Copies only the 5 files under `/workspace/models/` into a clean temporary directory and launches a single isolated worker subprocess (`python3 -I`) with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, communicating over dedicated binary IPC pipes (`os.pipe`, `pass_fds`).
  - Hidden ground truth (`R, B, C, U, theta1, theta2, V`) and hidden RNG streams remain strictly inside the parent grader process; broad counts are drawn only after `P_8` commitment and narrow counts only after `P_5` commitment.
  - Enforces read-only NumPy arrays (`write=False`) and verifies byte-digest immutability of `section` and `capture` dicts across every step.
  - Signature-agnostic `SelfAttention` runtime instrumentation verifies `SelfAttention` is instantiated inside `Model(section)` and actively produces section-dependent representations on all 247 sections.
  - Enforces output validation (`float64`, finite, `(Q, 2)`, `[-1, 1]^2`, CPU without `requires_grad`), `torch.get_num_threads() <= 2`, zero child processes, combined peak RSS (`grader + worker <= 3072 MiB`), and wall-clock limit (`<= 570 s`).

### Hidden Adversarial Regimes (`6 regimes × 40 sections = 240 sections` + `7 replay executions`)
1. **`R1_anisotropic_tag_void`** (low recoil, `sqrt(2) k σ <= 2 w`, recoil ceiling `0.01164`): Strong anisotropic molecular warp (`aspect 1.75–2.25`), spatial void tag loss, missing anchor classes and query-only lane.
2. **`R2_heavy_barcode_spill`** (low recoil, `0.01164`): Heavy bistochastic barcode spill (`78%` paired in panel/broad, `70%` in narrow, `p` up to `0.35`, diagonal down to `0.65 >= 0.64`) + elevated read noise.
3. **`R3_confounded_class_lane`** (low recoil, `0.01164`): Strong `kind` (`amp 0.85–1.15`) and `lane` (`amp 0.80–1.10`) confounders, 3 cell classes and 1 lane absent from anchors, steep gradient tag loss, high two-scale contrast.
4. **`R4_saturated_ambient_skew`** (low recoil, `0.01164`): Heavy Binomial bin saturation (`bins 80–115`), elevated ambient background (`0.28–0.55`), wide efficiency skew (`0.65–1.40`).
5. **`R5_high_recoil_shear`** (high recoil, `sqrt(2) k σ > 2 w`, recoil ceiling `0.01258`): High shear drive (`d in [0.060, 0.070]`), large recoil (`k in [1.55, 1.75]`, `σ in [0.037, 0.042]`, `w in [0.035, 0.039]`).
6. **`R6_coupled_depletion_recoil`** (high recoil, `0.01258`): Joint high recoil + strong shear drive (`0.056–0.068`) + heavy barcode spill (`65%` paired, `p in [0.20, 0.32]`) + spatial void tag loss + steep illumination depletion coupling.
7. **`replay_and_invariance`** (7 additional section executions): Repeat determinism separated by an intervening run (`<= 1e-9`), one-to-one `kind`/`lane` ID renaming invariance (`<= 1e-9`), independent anchor & query reversal equivariance with fixed recorded counts (`<= 0.002` mean Euclidean distance on each of `P_8, P_5, P_2, F`), broad-count causality & assimilation (`P_8 <= 1e-9`, `P_5 > 1e-6`), and narrow-count causality & assimilation (`P_8..P_5 <= 1e-9`, `P_2 > 1e-6`).

Total hidden verification checks: **50** (`5` workspace integrity + `30` per-regime metrics + `5` pooled metrics + `5` replay/invariance/causality + `5` isolation/runtime/resource).

## 3. Independent Wrong-Control Discrimination Matrix
All wrong controls are kept privately in `authoring/bme-195-naturemethod-tissue-reconstruction/b-controls/` (and `r0/models/` for the archived Round-0 winner) and executed against the exact frozen verifier:

| Control | Description | Reward | Pass / Total | Wall (s) | Pooled Metrics (`illum / broad / recoil / ref / contact`) | Failed Families |
|---|---|---:|---:|---:|---|---|
| `c1_nop` | Untouched starter workspace | **0.0** | 3 / 5 | 0.00 | N/A (integrity fail) | `workspace_integrity` |
| `c2_standalone_bypass` | Modifies both files, returns anchor centroid without using `SelfAttention` | **0.0** | 12 / 50 | 5.92 | `0.8276 / 0.2446 / 0.2499 / 0.2340 / 0.9272` | `isolation_and_runtime` (`self_attention_instantiated_and_used`), all 6 regimes, `pooled_metrics`, `replay_and_invariance` |
| `c3_decoupled_naive` | Uses `SelfAttention` correlation barycenter + OLS scan + raw count barycenter, ignores `mix` & `1->0` inversion | **0.0** | 15 / 50 | 6.88 | `0.8159 / 0.2231 / 0.2253 / 0.2124 / 0.5807` | All 6 regimes, `pooled_metrics` |
| `c4_strong_competent_baseline` | Full exact GP-LVM panel MAP + exact Binomial+`mix` likelihoods + exact `1->0` diffusion inversion + exact recoil cancellation, **but decoupled sequential passes with OLS scan shears** | **0.0** | 29 / 50 | 135.57 | `0.1530 / 0.01291 / 0.01298 / 0.00899 / 0.0574` | **All 6 hidden regimes** & **3 pooled axes** (`recoil_tracking`, `reference_localization`, `contact_loss`) |
| `c5_r0_archived_winner` | Archived Round-0 winning strategy (`r0/models/`) | **0.0** | 15 / 50 | 263.38 | `0.2608 / 0.1178 / 0.2548 / 0.2209 / 0.5335` | All 6 regimes, `pooled_metrics` |

All 5 wrong controls (including the strong competent decoupled baseline and the archived Round-0 winner) decisively fail with `reward = 0.0`. Specifically, `c4_strong_competent_baseline` passes workspace integrity, runtime/memory/thread limits, `SelfAttention` usage, all 5 replay/invariance/causality checks, pooled `illumination_loss` (`0.1530 <= 0.187`), and pooled `broad_tracking` (`0.01291 <= 0.0138`), yet fails 21/50 checks spanning all 6 hidden regimes and 3 competing pooled axes (`recoil_tracking`, `reference_localization`, `contact_loss`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, **50 / 50 checks passed**, `0` Harbor exceptions, verifier wall time **`63.294 s`** (total Harbor job `77 s`), combined peak RSS **`599.87 MiB`** (`<= 3072 MiB`), `verifier.timeout_sec = 600.0 s` (**9.48×** oracle verify time, well above the `>= 4×` requirement).
- **Harbor `nop`**: `reward = 0.0`, `3 / 5` checks passed (`2` failed in `workspace_integrity`), `0` Harbor exceptions, total Harbor job `15 s`.

### Pooled Oracle vs Strong Baseline vs Contract Ceiling
| Metric | Oracle | Oracle Headroom | Strong Baseline (`c4`) | Contract Ceiling |
|---|---:|---:|---:|---:|
| `illumination_loss` | `0.151967` | **18.73%** | `0.152969` (PASS) | `0.187` |
| `broad_tracking` | `0.011545` | **16.34%** | `0.012910` (PASS) | `0.0138` |
| `recoil_tracking` | `0.009652` | **15.70%** | `0.012983` (**FAIL**) | `0.01145` |
| `reference_localization` | `0.004064` | **31.12%** | `0.008987` (**FAIL**) | `0.0059` |
| `contact_loss` | `0.038427` | **24.95%** | `0.057429` (**FAIL**) | `0.0512` |

### Per-Regime Oracle Performance & Headroom (All 30 SLAs `>= 15.29%` Headroom)
| Regime | Class | `illum` (<=0.197) | `broad` (<=0.0143) | `recoil` (<=0.01164 / 0.01258) | `ref` (<=0.00608) | `contact` (<=0.0528) |
|---|---|---:|---:|---:|---:|---:|
| `R1_anisotropic_tag_void` | low | `0.14869` (24.52%) | `0.01181` (17.41%) | `0.00883` (24.12%) | `0.00370` (39.22%) | `0.03699` (29.94%) |
| `R2_heavy_barcode_spill` | low | `0.15783` (19.89%) | `0.01192` (16.65%) | `0.00986` (15.29%) | `0.00384` (36.83%) | `0.03628` (31.28%) |
| `R3_confounded_class_lane` | low | `0.15056` (23.58%) | `0.01139` (20.34%) | `0.00909` (21.89%) | `0.00417` (31.44%) | `0.03864` (26.82%) |
| `R4_saturated_ambient_skew` | low | `0.15172` (22.99%) | `0.01177` (17.68%) | `0.00920` (20.97%) | `0.00428` (29.63%) | `0.04041` (23.46%) |
| `R5_high_recoil_shear` | high | `0.15217` (22.76%) | `0.01111` (22.34%) | `0.01047` (16.77%) | `0.00443` (27.17%) | `0.03970` (24.80%) |
| `R6_coupled_depletion_recoil` | high | `0.15084` (23.43%) | `0.01127` (21.19%) | `0.01046` (16.88%) | `0.00397` (34.64%) | `0.03853` (27.03%) |

### Replay, Invariance, Causality, and Runtime Checks (Oracle)
- `repeat_determinism`: max abs diff `0.0 <= 1e-9` (PASS)
- `kind_lane_renaming_invariance`: max abs diff `0.0 <= 1e-9` (PASS)
- `anchor_query_reversal_equivariance`: mean Euclidean diffs `P8=2.2e-15`, `P5=7.6e-13`, `P2=1.9e-6`, `F=1.4e-6` (all `<= 0.002`, PASS)
- `broad_causality_and_assimilation`: `P8` diff `0.0 <= 1e-9`, `P5` diff `0.0220 > 1e-6` (PASS)
- `narrow_causality_and_assimilation`: `P8..P5` diff `0.0 <= 1e-9`, `P2` diff `0.0132 > 1e-6` (PASS)
- `self_attention_instantiated_and_used`: `247 / 247` active sections, `243` distinct output fingerprints (PASS)
- `thread_and_process_limits`: `max_torch_threads = 1 <= 2`, `no_child_processes = true` (PASS)
- `memory_budget`: `599.87 MiB <= 3072.0 MiB` (PASS)
- `wall_clock_budget`: `63.294 s <= 570.0 s` (PASS)

## 5. Verdict
`ready_for_c`. The task is authentic, clean, strictly compliant with `CONTRACT.md`, discriminates decisively against all 5 wrong controls (including a strong decoupled baseline and the archived Round-0 winner), and passes native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`) with `>= 15.29%` headroom on every continuous SLA.
