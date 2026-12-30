# Role B Independent Verification Report — `bme-131-physicsinmed-dp-mdm-detail-preserv`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Independence**: Only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were read before independently designing, implementing, and freezing the complete hidden verifier under `tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/tests/`. `solution/` was not read until after the initial native Harbor `oracle`/`nop` run against the frozen verifier.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Docker Base & Permissions**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, pins single-threaded BLAS/OpenMP and `PYTHONDONTWRITEBYTECODE=1`, and matches `task.toml` (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: Confirmed genuine integration into the upstream multi-coil MRI reconstruction stack (`physics.py` `fft2c/ifft2c/im2row/row2im`, `SAKE.py` `project` + `Receiver`, `sampling.py` `k2wgt/wgt2k/pc_mean` + `Prior`, and `engine.py` lockstep 25-level 3-stage Predictor-Corrector schedule). No regression to toy stdin/stdout or generic ML puzzles.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and internally consistent on signal physics, affine multi-shot drift, navigator/main sampling structure, interference model, immutable prefixes/modules, exact execution counts, replay determinism, resource limits, and all 25 binary evaluation thresholds.
  - *Note on Blind B0 Smoothness Calibration*: The first blind generator run included narrow 5-pixel Gaussian bumps (`bw = 0.16` in normalized `[-1, 1]` coordinates) in `f`, producing near-Nyquist `0.87 rad/pixel` jumps at `t_3` (not genuinely smooth B0 fields). Updating `bw` to `[0.45, 0.75]` (broad smooth susceptibility variations plus smooth cubic/quadratic/sinusoidal modes still reaching `±146 Hz` with `> 2.5` full phase wraps across FOV) and calibrating noise floors immediately restored full physical validity with clean oracle headroom across all 24 trains.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Four clean, offline files inside `tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/tests/` (no separate `tests/Dockerfile`, no `__pycache__`, no archives):
- `test.sh`: Entrypoint with `trap cleanup EXIT`, creating `/logs/verifier`, staging temp dir, running `run_verifier.py`, and guaranteeing valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
- `workloads.py`: Deterministic, offline synthetic generator creating 24 independent four-echo MR trains (6 per protocol) strictly adhering to every `CONTRACT.md` invariant, plus exact double-precision evaluation of all 5 metrics (`Detail`, `Unseen`, `Decay`, `Calibration`, `Inlier`).
- `worker.py`: Unprivileged (`uid=65534, gid=65534`), single-threaded BLAS, fresh-interpreter worker with `RLIMIT_CORE=0`, `RLIMIT_FSIZE=1 MiB`, read-only working directory, read-only staged imports, binary pipe IPC (keeping `stdout` reserved for empty-stdout enforcement), input immutability SHA-256 verification, pre/post fixed-function bytecode & identity anti-monkey-patch checks, exact direct-caller schedule instrumentation (`4` `SAKE.project`, `600` `Prior.estimate`, `600` `sampling.pc_mean`, `600` `Receiver.update` in exact `(step, stage, correct, echo)` order), strict ordinary-`ndarray`/numeric-dtype/bounds validation on every intermediate call, and `ru_maxrss` peak RSS tracking.
- `run_verifier.py`: Orchestrates 7 verification families (`62` total hidden checks), running up to 2 parallel single-threaded workers on 2 CPU cores with per-scan `120s` timeout, fresh-interpreter byte-for-byte replay on `train_18_bursts`, unprivileged `/tmp` disk-write auditing, and `0.2s` background cgroup working-set (`memory.current - inactive_file`) monitoring.

### Hidden Verification Families (7 Families, 62 Checks)
1. `integrity_and_contract` (29 checks): regular files `<= 1 MiB`, SHA-256 byte-identity of `engine.py` & `physics.py`, SHA-256 prefix byte-identity of `sampling.py` & `SAKE.py` through `# Editable implementation below\n`, zero unprivileged disk writes, and 24 per-train isolated execution checks (empty stdout, immutable inputs, zero monkey-patching, exact `4/600/600/600` schedule calls, valid ndarray bounds & finiteness).
2. `determinism_and_resources` (4 checks): byte-exact replay of `Z (complex64)` and `p (float64)` in a fresh interpreter on `train_18_bursts`, max worker peak RSS `< 3 GiB`, peak container working set `< 3 GiB`, total wall time `<= 600s`.
3. `protocol_staggered` (6 trains): sheared/staggered diagonal sampling & shot assignment spanning `56x64` to `88x80`, `C in {4, 6, 8, 10}`, `S in {3, 4, 5, 6, 7, 9}`.
4. `protocol_periodic` (6 trains): coherent periodic row/column line undersampling (`R=2` and `R=3`, staggered offsets across echoes) spanning `64x64` to `88x88`, `C in {6, 8, 10, 12}`, `S in {2, 4, 5, 6, 7, 8}`.
5. `protocol_late` (6 trains): variable-density sampling with reduced late coverage (`~66% -> 58% -> 46% -> 34%` across echoes 0..3) spanning `56x56` to `96x80`, `C in {6, 8, 10}`, `S in {3, 4, 5, 6, 7, 8}`.
6. `protocol_bursts` (6 trains): random sampling with clustered multi-bin (`2x2` to `4x5`), multi-coil (`1..3` coils) unflagged RF interference bursts (~6% peripheral entries) spanning `64x64` to `96x96`, `C in {6, 8, 10, 12}`, `S in {4, 5, 6, 7, 9}`.
7. `pooled_quality` (5 checks): equal-weight arithmetic mean across all 24 trains for each of the 5 metrics against `CONTRACT.md` pooled limits.

All 24 phantoms include compact air support, supersampled partial-volume boundaries, 1–2 px bright vessels & dark/fat septa, mixed water-fat cancellation (`W0 ≈ F0`), fat-dominant opposed-phase sign flips (`F0 > W0`), sharp high-`R` iron/hemorrhage transitions (`R` up to `116 s^-1`) next to low-`R` fluid (`R ~ 3–14 s^-1`), wrapping smooth `phi`, wrapping smooth `f` up to `±146 Hz`, affine multi-shot drift up to `±(1.48, 1.96, 1.96)`, coil-varying Gaussian noise, and noisier central `5x5` navigators.

## 3. Wrong-Control Discrimination Matrix
Private control generators are stored in `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/b-controls/` (never inside `tasks/`). Every wrong control scored `0.0`:

| Control | Description | Reward | Checks Passed | Families Failed | Pooled `Detail` / `Unseen` / `Decay` / `Calib` / `Inlier` |
|---|---|---:|---:|---:|---|
| **Control 1: `nop`** (Harbor) | Untouched starter workspace | **0.0** | 33 / 62 | 5 / 7 (all 4 protocols + pooled) | `1.12821` / `1.21341` / `0.26777` / `1.95654` / `0.21080` |
| **Control 2: `standalone-bypass`** | Valid file prefixes, runtime monkey-patch of `engine.pc_mean` | **0.0** | 8 / 62 | 7 / 7 (caught by anti-bypass) | Rejected at runtime (`RuntimeError: runtime monkey-patch detected on engine.pc_mean`) |
| **Control 3: `decoupled-nav-only`** | Navigator-only `P`, `gain=1`, no peripheral refinement, no outlier rejection, no multi-echo coupling | **0.0** | 33 / 62 | 5 / 7 (all 4 protocols + pooled) | `0.45595` / `0.63479` / `0.16598` / `0.21780` / `0.10384` |
| **Control 4: `strong-competent-baseline`** | Bug-free inverse-variance CG-SENSE + nav-init per-echo IRLS peripheral shot calibration + adaptive MAD outlier rejection (no multi-echo physics or affine drift) | **0.0** | 33 / 62 | 5 / 7 (`0/24` trains pass, `0/5` pooled) | `0.09183` / `0.11987` / `0.03730` / `0.04394` / `0.01960` |
| **Control 5: `affine-cgsense-baseline`** | Same as Control 4 **plus** full joint affine multi-echo shot calibration (missing only coupled 5-param water-fat-B0-R2* temporal prior) | **0.0** | 33 / 62 | 5 / 7 (`0/24` trains pass, `0/5` pooled) | `0.08544` / `0.11403` / `0.03621` / `0.03961` / `0.01894` |
| **Control 6: `r0-winning-strategy-adapted`** | Archived Round-0 `gpt-6.2-sol medium` winning strategy adapted to Round 1 (joint CG-SENSE + affine multi-echo shot calibration + robust outlier rejection + edge-aware Huber-TV + air suppression; lacks multi-echo water-fat-B0-R2* physics) | **0.0** | 34 / 62 | 5 / 7 (`0/24` trains pass, `1/5` pooled — passes `Inlier` only) | `0.01611` / `0.01725` / `0.00736` / `0.00887` / `0.00776` |

All three strong classical baselines (Controls 4, 5, and the Round-0 winning strategy Control 6) pass `29/29` integrity/contract checks and `4/4` determinism/resource checks cleanly. Even Control 6 (which passes `Inlier` on all 4 protocols and pooled at `0.00776`) still fails `0/24` trains and `4/5` pooled metrics (`Detail` `1.92×`, `Unseen` `1.99×`, `Decay` `1.61×`, `Calibration` `3.01×` over limit).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `62 / 62` checks passed, `0` exceptions, Harbor total runtime `63s`, verifier runtime **`46.587s`** (`verifier.timeout_sec = 600s` is **12.9×** oracle verify time, exceeding `>= 4×`).
- **Harbor `nop`**: `reward = 0.0`, `33 / 62` checks passed (`0 / 29` quality checks), `0` exceptions, Harbor total runtime `45s`, verifier runtime `28.108s`.
- **Oracle Resource & Determinism Telemetry**:
  - Byte-exact replay (`train_18_bursts`): **PASS** (`Z` complex64 and `p` float64 match byte-for-byte)
  - Max worker peak RSS: **`219.43 MiB`** (`< 3072 MiB` limit)
  - Peak container working set: **`382.49 MiB`** (`< 3072 MiB` limit)

### Oracle vs Strong Round-0 Baseline (Ctrl 6) vs Contract Limits & Headroom
| Scope | Detail (Oracle / Ctrl6 / Limit / Headroom) | Unseen (Oracle / Ctrl6 / Limit / Headroom) | Decay (Oracle / Ctrl6 / Limit / Headroom) | Calibration (Oracle / Ctrl6 / Limit / Headroom) | Inlier (Oracle / Ctrl6 / Limit / Headroom) |
|---|---|---|---|---|---|
| **Pooled mean** | `0.00615` / `0.01611` / `0.00840` (**+26.8%**) | `0.00476` / `0.01725` / `0.00868` (**+45.1%**) | `0.00299` / `0.00736` / `0.00456` (**+34.5%**) | `0.00193` / `0.00887` / `0.00295` (**+34.5%**) | `0.00782` / `0.00776` / `0.01105` (**+29.2%**) |
| **Staggered max** | `0.00578` / `0.01140` / `0.00995` (**+41.9%**) | `0.00465` / `0.01227` / `0.00940` (**+50.5%**) | `0.00290` / `0.00557` / `0.00490` (**+40.8%**) | `0.00181` / `0.01044` / `0.00310` (**+41.6%**) | `0.00762` / `0.00732` / `0.01110` (**+31.4%**) |
| **Periodic max** | `0.00769` / `0.01734` / `0.00971` (**+20.8%**) | `0.00532` / `0.01706` / `0.00945` (**+43.7%**) | `0.00362` / `0.00726` / `0.00545` (**+33.6%**) | `0.00234` / `0.01186` / `0.00350` (**+33.2%**) | `0.00796` / `0.00761` / `0.01345` (**+40.8%**) |
| **Late max** | `0.00611` / `0.01298` / `0.00905` (**+32.5%**) | `0.00666` / `0.02274` / `0.01260` (**+47.1%**) | `0.00349` / `0.00832` / `0.00555` (**+37.1%**) | `0.00211` / `0.00742` / `0.00324` (**+34.7%**) | `0.00744` / `0.00716` / `0.01140` (**+34.8%**) |
| **Bursts max** | `0.00748` / `0.04278` / `0.01165` (**+35.8%**) | `0.00497` / `0.04047` / `0.01270` (**+60.9%**) | `0.00390` / `0.02152` / `0.00645` (**+39.6%**) | `0.00219` / `0.01833` / `0.00418` (**+47.6%**) | `0.01054` / `0.01213` / `0.01600` (**+34.1%**) |

Every continuous SLA has `>= 20.8%` oracle headroom (binding axis `Periodic Detail`: `+20.8%`, `Pooled Detail`: `+26.8%`).

## 5. Verdict
**`ready_for_c`** — Independent blind hidden verifier, 6 wrong controls (including the archived Round-0 winning strategy adapted to Round 1, all `0.0`), Docker hygiene cleanup (`bmebench-b-bme-131-physicsinmed-dp-mdm-detail-preserv:verify` removed), and native Harbor 0.28.0 `oracle = 1.0` / `nop = 0.0` verification all succeeded cleanly.
