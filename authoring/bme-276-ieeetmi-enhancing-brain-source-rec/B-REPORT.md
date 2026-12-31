# BME-Bench v1.0 — Role B Blind Independent Verifier Report

**Task ID:** `bme-276-ieeetmi-enhancing-brain-source-rec`  
**Theme / Stack:** `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 threads, 4 GiB RAM)  
**Verdict:** `ready_for_c`

---

## 1. Blind Pre-Check, Day-1 Anonymity & Real-BME-Systems Authenticity

1. **Strict Blindness:** The complete hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/worker_exec.py`) was designed, calibrated from first-principles physics, and frozen purely from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) and the anatomical head models (`tests/head0.npz`, `tests/head1.npz`), without reading `solution/` or any Role A authoring logs/verifiers.
2. **Day-1 Anonymity & Zero Provenance Leaks:** Audited `instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/EEG_forward_model.py`, `environment/unet.py`, `environment/smoke.py`, and `tests/head0.npz` / `tests/head1.npz` (fixed zip timestamps `1980-01-01 00:00:00`, numeric arrays only). Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found. Required BSD-3 and MIT notices remain in `tests/NOTICE`.
3. **Container & Runtime Hygiene:** `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, preserves default `root` user (required by Harbor Codex), and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
4. **Real-BME-Systems Authenticity:** Genuine two-stage volumetric EEG source imaging inverse problem embedded directly in the upstream `EEGforward` (`inverse_filter`, volumetric lattice `vector_to_volume`/`volume_to_vector`) and `SpatialBlock` (`unet.py`) pipeline over real 3D anatomical 14 mm rotated-lattice head lead fields (`head0.npz`: $M=61, N=599$; `head1.npz`: $M=61, N=531$). Solving the task requires tightly coupled multi-mechanism inference across each 448-event session: exact sensor voltage recovery through the nominal block-weight inverse operator $P$, robust rejection of isolated signed electrode contact transients, joint session-wide estimation of positive amplifier gains $g$ and tissue conductivity mix $\lambda \in [0, 1]$, and uncertainty-aware spatial current estimation (avoiding both diffuse linear spread and sharp MAP peak/width overfitting). No ambiguities or contradictions were found in `CONTRACT.md`.

---

## 2. Independent Verifier Architecture (`tasks/.../tests/`)

- **`test.sh`**: Main-container Harbor 0.28.0 entrypoint. Creates `/logs/verifier`, configures 2-thread BLAS/Torch limits, cleans temporary guards via `trap cleanup EXIT`, invokes `timeout 560 python3 /tests/run_verifier.py`, and guarantees valid `results.json` + `reward.txt` (`0.0`) on any unexpected crash or timeout.
- **`run_verifier.py`**:
  - Performs static contract verification (exact SHA-256 check of immutable prefixes through `# EDIT BELOW\n` and AST verification that both `EEGforward.condition` and `SpatialBlock.forward` changed from starter).
  - Copies **only** `/workspace/EEG_forward_model.py` and `/workspace/unet.py` into a fresh isolated temporary directory (`PYTHONPATH=<isolated_dir>`, `cwd=<isolated_dir>`, `/workspace` excluded).
  - Generates all 12 hidden acquisition sessions ($B = 448$ snapshots each; 5,376 events total) from `head0.npz` and `head1.npz` using fixed deterministic seeds. Only sensor inputs `(fields, xyz, ijk, sensors, noise)` are written to the worker's input directory; ground truth `(X_true, L_true)` remains strictly inside the parent grader process.
  - Spawns `worker_exec.py` as a clean isolated child subprocess (shared Python process constructing a fresh `EEGforward` per session, plus a trailing re-run of session 0 after all 12 sessions to prove determinism and zero cross-session state leakage).
  - Evaluates all 8 verification families (20 total cases) using exact unrounded `float64` contract formulas with inclusive upper bounds and zero tolerance.
- **`worker_exec.py`**:
  - Instruments `EEGforward.condition` and `SpatialBlock.forward` non-invasively to verify: exact 1-to-1 two-stage call wiring, `(B, 3, 16, 16, 16)` finite CPU float tensor output from `SpatialBlock.forward`, non-triviality of both stages (catches pass-through `condition` returning untouched `volume` / `(volume, noise)` and pass-through `SpatialBlock.forward`), immutability of fixed `EEGforward` methods (`forward`, `pseudo_inv_specific`, `vector_to_volume`, `volume_to_vector`, `forward_specific`, `inverse_filter`), zero bytes on both Python `sys.stdout` and OS fd 1, and peak process RSS (`VmHWM` / `ru_maxrss`).

---

## 3. Hidden Verification Families (8 Families, 20 Cases, 12 Sessions)

| # | Family | Cases | Band / Scope | Adversarial Clinical / Physical Stress |
|---|---|---|---|---|
| 1 | `contract_and_integrity` | 4 | Static + Runtime | Prefix SHA-256, AST suffix mutation, isolated 2-file import, two-stage wiring, anti-bypass pass-through detection, fixed-method immutability, zero stdout |
| 2 | `invariants_and_resources` | 4 | Global (5,376 events) | Hard bounds (`finite`, $0.05 \le \|Y\|_F \le 4.0$ nA·m), Pooled 12-session SLA, determinism & cross-session independence ($\max|Y_{\text{rerun}} - Y_0| \le 10^{-7}$), combined peak RSS $\le 3072$ MiB |
| 3 | `baseline_calibration_regimes` | 2 | Band A (`A1`, `A2`) | Multi-subject (`head0`/`head1`) moderate noise (`0.07–0.22`), gains (`±0.32..0.36`), $\lambda \in \{0.35, 0.68\}$, $M \in \{61, 59\}$, moderate transients |
| 4 | `conductivity_and_gain_shift` | 3 | Band A (`A3`, `A4`), Band B (`B1`) | Near-extreme conductivity shift ($\lambda \in \{0.92, 0.96, 0.98\}$ away from nominal `fields[0]`) coupled with bimodal amplifier gain skew ($\log g \in [-0.50, 0.50]$, up to $2.72\times$) |
| 5 | `contact_transient_adversarial` | 2 | Band A (`A5`), Band B (`B2`) | High-rate isolated electrode faults (55%–65% of events, 1–4 bad channels, mixed signs + occasional same-sign clusters, $2.0$–$8.0\times$ clean std) |
| 6 | `width_distribution_shift` | 2 | Band A (`A6`), Band B (`B3`) | Shifted session spatial width priors: broad diffuse generators (`21–30 mm`, `A6`) vs narrow focal generators (`10–17 mm`, `B3`) |
| 7 | `rotated_lattice_and_montage_dropout` | 2 | Band A (`A7`), Band B (`B4`) | Proper 3D rotated/permuted `ijk` storage indices misaligned with head `(x, y, z)` axes + montage dropout down to exact contract minimum $M = 50$ |
| 8 | `high_noise_heteroscedastic_stress` | 1 | Band B (`B5`) | Heavy-tailed log-uniform event noise (`0.06–0.46` clean std), strongly heteroscedastic sensor profile (`exp(±0.65)`, ~3.7× sensor ratio), $M = 51$, $\lambda = 0.85$, bimodal gain skew |

---

## 4. Mandatory Discrimination Controls Matrix (5 Independent Wrong Controls)

All controls were stored privately in `authoring/.../b-controls/` and executed inside Docker (`--cpus=2`, 2-thread BLAS/Torch) against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Metrics (`Cur / Dir / Tr / Peak / Fld`) | Key Failure Modes |
|---|---|---:|---:|---:|---|---|
| 1. `nop` | Untouched starter workspace | **0.0** | 0 / 2 | 1 (aborted at static) | N/A | Both editable suffixes unchanged from starter |
| 2. `standalone-bypass` | Stage 1 packs raw `(volume, noise)` untouched; Stage 2 runs standalone rescaling | **0.0** | 6 / 20 | **8 / 8** | `1.261 / 0.586 / 20.87 / 0.555 / 0.364` | Caught by `two_stage_pipeline_and_anti_bypass` (trivial pass-through) + fails all 12 sessions & pooled |
| 3. `decoupled-static` | Genuine two-stage: sensor recovery + per-event MAD clip + static $L_0$ whitened MNE + power sharpen | **0.0** | 7 / 20 | **7 / 8** | `1.092 / 0.523 / 23.15 / 0.806 / 0.914` | Passes integrity; fails all 12 sessions & all 5 pooled axes (ignores $g$, $\lambda$, Gaussian spatial model) |
| 4. `strong-competent-baseline` | Bug-free 2-step session gain estimation + Huber IRLS + full parametric Gaussian **MAP** search ($N$ voxels × 15 widths, fixed $\lambda = 0.5$) | **0.0** | 10 / 20 | **7 / 8** | `0.300 / 0.0388 / 2.394 / 0.359 / 0.0650` | Passes integrity + 2 sessions (`A6`, `A7`); fails 9/12 sessions & 4/5 pooled axes (`Cur`, `Tr`, `Peak`, `Fld`) due to MAP peak/width bias + fixed $\lambda$ |
| 5. `strong-mmse-fixed-lambda` | Ultra-strong ablation: full Bayesian **MMSE** posterior mean + 3-step session gain + Huber IRLS, fixing $\lambda = 0.5$ | **0.0** | 17 / 20 | **2 / 8** | `0.235 / 0.0331 / 1.865 / 0.288 / 0.0536` | Fails `conductivity_and_gain_shift` (`A3`: `Cur=0.2585`, `Peak=0.3601`; `A4`: `Peak=0.3307`) & `pooled_12_session_sla` (`Peak=0.2875 > 0.277`), proving joint $\lambda$ estimation is strictly required |

---

## 5. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

- **Harbor `oracle` job:** `reward.txt = 1.0`, `20/20` cases passed across `8/8` families, **0 Harbor exceptions**, total Harbor job runtime **36 s**, verifier execution time **22.234 s** (`worker_wall_sec = 20.405 s`), `timeout_sec = 600.0 s` (**27.0×** verify runtime).
- **Harbor `nop` job:** `reward.txt = 0.0`, `0/2` passed (static contract failure), **0 Harbor exceptions**, total Harbor job runtime **14 s**.
- **Oracle Resource & Invariants:** Combined peak RSS **1636.53 MiB** (`worker = 1480.21 MiB`, `grader = 156.32 MiB`, well within `3072 MiB`), determinism & cross-session independence `max_abs_diff = 0.0`, all 5,376 events satisfy hard bounds (`finite` and $0.05 \le \|Y\|_F \le 4.0$).

### Oracle Quantitative Performance & Headroom (All 65 Continuous Axes $\ge 24.7\%$)

| Scope / Session | Band | Current (Headroom) | Direction (Headroom) | Transport mm (Headroom) | Peak (Headroom) | Field (Headroom) | Min Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (12 sessions)** | **P** | **0.1818 (26.4%)** | **0.0289 (27.4%)** | **1.547 (26.0%)** | **0.2038 (26.4%)** | **0.0442 (25.7%)** | **25.7%** |
| `A1_h0_balanced` | A | 0.1555 (37.8%) | 0.0239 (44.4%) | 1.276 (38.1%) | 0.1941 (36.6%) | 0.0350 (44.4%) | 36.6% |
| `A2_h1_balanced` | A | 0.1519 (39.2%) | 0.0254 (41.0%) | 1.176 (42.9%) | 0.1993 (34.9%) | 0.0354 (43.8%) | 34.9% |
| `A3_h0_high_cond_gain` | A | 0.1653 (33.9%) | 0.0243 (43.4%) | 1.357 (34.1%) | 0.2015 (34.1%) | 0.0366 (42.0%) | 33.9% |
| `A4_h1_extreme_cond_gain` | A | 0.1488 (40.5%) | 0.0270 (37.2%) | 1.151 (44.1%) | 0.1879 (38.6%) | 0.0393 (37.6%) | 37.2% |
| `A5_h0_heavy_transients` | A | 0.1643 (34.3%) | 0.0239 (44.5%) | 1.423 (30.9%) | 0.1918 (37.3%) | 0.0365 (42.0%) | 30.9% |
| `A6_h1_broad_shift` | A | 0.1220 (51.2%) | 0.0287 (33.2%) | 1.206 (41.5%) | 0.1168 (61.8%) | 0.0408 (35.2%) | 33.2% |
| `A7_h1_rotated_ijk` | A | 0.1503 (39.9%) | 0.0251 (41.6%) | 1.111 (46.1%) | 0.2033 (33.5%) | 0.0354 (43.8%) | 33.5% |
| `B1_h0_severe_cond_gain` | B | 0.2253 (33.7%) | 0.0338 (37.3%) | 2.099 (37.5%) | 0.2211 (36.8%) | 0.0545 (33.6%) | 33.6% |
| `B2_h1_extreme_transients` | B | 0.2243 (34.0%) | 0.0358 (33.6%) | 1.921 (42.8%) | 0.2468 (29.5%) | 0.0573 (30.1%) | 29.5% |
| `B3_h0_narrow_shift` | B | 0.2200 (35.3%) | 0.0295 (45.4%) | 1.599 (52.4%) | 0.2387 (31.8%) | 0.0450 (45.1%) | 31.8% |
| `B4_h0_min_montage_rot` | B | 0.2233 (34.3%) | 0.0312 (42.3%) | 2.056 (38.8%) | 0.2170 (38.0%) | 0.0532 (35.1%) | 34.3% |
| `B5_h1_high_noise_hetero` | B | 0.2310 (32.0%) | 0.0381 (29.4%) | 2.192 (34.8%) | 0.2276 (35.0%) | 0.0617 (24.7%) | 24.7% |

*(Limits — Pooled: `0.247 / 0.0398 / 2.09 / 0.277 / 0.0595`; Band A: `0.250 / 0.043 / 2.06 / 0.306 / 0.063`; Band B: `0.340 / 0.054 / 3.36 / 0.350 / 0.082`.)*
