# Role B Independent Blind Verification Report — `bme-276-ieeetmi-enhancing-brain-source-rec` (Round 2)

## 1. Blind Independence & Real-BME-Systems Pre-Check

- **Strict blind protocol**: Designed, implemented, and froze the entire Round 2 hidden verifier (`tasks/bme-276-ieeetmi-enhancing-brain-source-rec/tests/{test.sh,verify_grader.py,verify_worker.py}`) using **only** agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) plus the retained head fixtures (`tests/head0.npz`, `tests/head1.npz`, `tests/NOTICE`). `tasks/bme-276-ieeetmi-enhancing-brain-source-rec/solution/` was never inspected.
- **Public SHA-256 verification**: All 7 public files matched `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 anonymity & provenance audit**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs found across `instruction.md`, `task.toml`, `environment/**`, and `tests/{head0.npz,head1.npz}`. Both `.npz` head fixtures have fixed `(1980, 1, 1, 0, 0, 0)` timestamps and empty extra fields; `tests/NOTICE` retains both BSD 3-Clause and MIT notices outside `/workspace`.
- **Docker & environment**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets deterministic 2-thread CPU environment variables, and requests `gpus = 0`, `cpus = 2`, `memory_mb = 4096`.
- **Real-BME-Systems authenticity**: Verified genuine two-stage volumetric EEG source imaging problem built on real 61-channel dual-conductivity head lead fields (`head0.npz`: 599 sites, `head1.npz`: 531 sites, 14 mm rotated lattice), upstream `EEGforward` + iterative block-weighted eLORETA-style `inverse_filter`, 3D volumetric voxel mapping, and `SpatialBlock` refinement under coupled cable reconnection, unknown lead-field mixing $\lambda \in [0, 1]$, intermittent train-coherent neural background bursts sharing the same volume conductor, pre-amp reference fluctuations, post-amp cable pickup, heteroscedastic sensor noise, and sparse multi-channel contact faults.
- **Contract audit**: `environment/CONTRACT.md` is unambiguous, self-consistent, and mathematically complete across measurement physics, interface rules, hard bounds, determinism, budgets, and acceptance ceilings.

## 2. Independent Round 2 Hidden Verifier Architecture

Located in `tasks/bme-276-ieeetmi-enhancing-brain-source-rec/tests/`:
- `test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread CPU env vars, cleans up temp workspace via `trap cleanup EXIT`, runs `verify_grader.py` under the 560 s grader timeout, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission on any crash or timeout.
- `verify_grader.py`: Performs static/AST/prefix-hash integrity checks, generates 8 independent hidden sessions (`MASTER_SEED = 2026123102`, 5120 total events = 8 × 20 trains × 32 events) strictly from `CONTRACT.md`, launches `verify_worker.py` in an isolated clean temporary directory containing only copied `EEG_forward_model.py` and `unet.py` (with `510.0 s` wall timeout), audits combined peak RSS (`<= 3072 MiB`), hard norm bounds (`[0.05, 4.0]` nA·m), repeat determinism of Session 0 after Session 7 (`<= 1e-7` nA·m), and all 25 unrounded float64 SLA ceilings (5 scopes × 5 metrics).
- `verify_worker.py`: Loads only public inputs before importing candidate code and unlinks the input file immediately; verifies clean-dir import, immutable method provenance (`co_firstlineno <= marker_line`), exact 1× execution of `EEGforward.condition` and `SpatialBlock.forward` per session, exact object identity of `features`, cryptographic hash non-triviality of `features` (rejects cloned/unchanged `volume`/`noise` or trivial containers) and `refined` (rejects tensor identical to `features` or input `volume`), exact `volume_to_vector` output match, immutability of model arrays/methods, `<= 2` torch threads, and strict stdout silence.

### Hidden Session Matrix (`MASTER_SEED = 2026123102`)

| Session | Head Fixture (N) | Retained Electrodes (M) | Lead-Field Blend $\lambda$ | Log-Gain Bound $G$ | Reconnection Split | Target Width Cohort (mm) |
|---:|---|---:|---:|---:|---:|---|
| 0 | `head0.npz` (599) | 54 | 0.22 | 0.44 | 288 | [12.0, 22.0] |
| 1 | `head1.npz` (531) | 58 | 0.78 | 0.39 | 352 | [16.0, 26.0] |
| 2 | `head0.npz` (599) | 51 | 0.63 | 0.49 | 256 | [18.0, 28.0] |
| 3 | `head1.npz` (531) | 60 | 0.14 | 0.41 | 384 | [10.0, 20.0] |
| 4 | `head0.npz` (599) | 57 | 0.91 | 0.37 | 320 | [20.0, 30.0] |
| 5 | `head1.npz` (531) | 52 | 0.47 | 0.47 | 288 | [14.0, 24.0] |
| 6 | `head0.npz` (599) | 61 | 0.08 | 0.43 | 352 | [10.0, 22.0] |
| 7 | `head1.npz` (531) | 55 | 0.84 | 0.45 | 320 | [18.0, 30.0] |

### Hidden Verification Families (55 Mandatory Checks across 8 Families)

1. `static_interface` (14 checks): UTF-8 regular files, byte-exact prefixes through `# EDIT BELOW\n`, edited bodies, valid AST, no redefinitions, no banned I/O/frame-inspection/network ops, exact signatures & non-trivial bodies.
2. `runtime_pipeline` (11 checks): clean exit, clean-dir import, fixed methods intact, two-stage 1× call & identity contract, non-trivial `features`, non-identical `refined`, exact `volume_to_vector` gather, array immutability, no runtime method mutation, thread cap `<= 2`, stdout silence.
3. `physical_bounds_and_determinism` (5 checks): worker wall time `<= 510 s`, combined peak RSS `<= 3072 MiB`, all 5120 maps finite, all norms in `[0.05, 4.0]` nA·m, Session 0 repeat max abs diff `<= 1e-7` nA·m.
4. `regime_reference` (5 checks): Current, Quiet, Transport, Peak, Burst in Reference regime (`R=1.30, C=0.65, p_fault=0.35, frac in [0.12, 0.28]`).
5. `regime_pickup` (5 checks): 5 metrics in Pickup regime (`R=0.70, C=1.30, p_fault=0.45, frac in [0.15, 0.30]`).
6. `regime_contact` (5 checks): 5 metrics in Contact regime (`R=0.75, C=0.80, p_fault=0.80, frac in [0.15, 0.29]`).
7. `regime_noise` (5 checks): 5 metrics in Noise regime (`R=0.60, C=0.70, p_fault=0.40, frac in [0.24, 0.39]`).
8. `pooled_sla` (5 checks): 5 pooled metrics equally averaged across the 8 sessions.

## 3. Wrong-Control Discrimination Matrix

All private controls live under `authoring/bme-276-ieeetmi-enhancing-brain-source-rec/b-controls/r2/` and were executed inside fresh `--rm --cpus=2 --memory=4096m` containers against the frozen `/tests/` verifier.

| Control | Description | Reward | Pass / Total | Worker Wall (s) | Combined RSS (MiB) | Pooled Current (`<=0.4730`) | Pooled Quiet (`<=0.1209`) | Pooled Transport (`<=4.625`) | Pooled Peak (`<=0.3743`) | Pooled Burst (`<=0.2066`) | Key Failure Mechanism |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. `nop` | Untouched starter workspace | **0.0** | 10 / 14 | — | — | — | — | — | — | — | Fails `static_interface` (unchanged starter bodies) |
| 2. `standalone-bypass` | Returns `(volume.clone(), noise.copy())` from `condition` to bypass Stage 1 | **0.0** | 29 / 55 | 12.53 | 1609.87 | 1.5175 | 0.6691 | 25.07 | 0.5205 | 0.9835 | Caught by `runtime_pipeline: features_non_trivial` + 0/25 SLAs |
| 3. `decoupled-static` | Exact sensor recovery via `P` + static noise-weighted Tikhonov ridge with `L0` | **0.0** | 29 / 55 | 9.91 | 1474.08 | 2.5571 | 0.6554 | 25.94 | 1.1935 | 1.5728 | Fails norm bound + 0/25 SLAs (ignores gains, pickup, faults, bg) |
| 4. `strong-competent-baseline` | Full 2-stage classical solver: split detection, segment gains, pickup PCA, Huber IRLS faults, per-train PC burst subtraction, $\lambda$ grid, Gaussian spatial MAP | **0.0** | 30 / 55 | 25.99 | 1466.61 | 1.0259 | 0.5021 | 21.72 | 0.7455 | 0.7432 | Passes all 30 pipeline/bounds checks; fails 0/25 SLAs across all 5 scopes |
| 5. `r1-winner` (archived Round 1 winner) | Archived `a-controls/r1_winner` (exact profile likelihood, gains, pickup, faults, $\lambda$, assignment, no train-bg separation) | **0.0** | 35 / 55 | 147.09 | 1818.70 | 1.0237 | **0.1107** | 17.11 | 0.3941 | 1.4156 | Passes all 5 Quiet ceilings, fails 20/25 SLAs (Burst/Current/Transport/Peak in all regimes) |
| 6. `strong-r1-plus-2step-pca` | Archived Round 1 winner upgraded with classical 2-step per-train rank-1 PCA burst projection | **0.0** | 30 / 55 | 185.67 | 1815.94 | 0.7569 | 0.2360 | 10.13 | 0.4345 | 0.6086 | Passes all 30 pipeline/bounds checks; cuts Burst/Current vs `r1-winner`, breaks Quiet, fails 0/25 SLAs |

All 6 wrong controls (including both the archived Round 1 winning strategy and its classical 2-step per-train PCA upgrade) fail cleanly with `reward = 0.0`.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle` job**: `synth/b-verify-jobs/bme-276-ieeetmi-enhancing-brain-source-rec-oracle`
  - **Reward**: `1.0` (`55 / 55` checks passed, `0` Harbor exceptions)
  - **Timing**: `worker_wall_sec = 57.02 s`, `total_wall_sec = 58.62 s` (Harbor job wall `80 s`), `verifier.timeout_sec = 600.0 s` (**10.2×** oracle verify time, well above the `>= 4×` requirement)
  - **Memory**: `grader_peak_rss = 131.80 MiB`, `worker_peak_rss = 1732.48 MiB`, `combined_peak_rss = 1864.27 MiB <= 3072.00 MiB` (`39.3%` headroom)
  - **Determinism & Bounds**: Session 0 repeat max abs diff = `0.0 <= 1e-7` nA·m; gathered norms in `[0.350000, 1.650000]` inside `[0.05, 4.0]` nA·m.
- **`nop` job**: `synth/b-verify-jobs/bme-276-ieeetmi-enhancing-brain-source-rec-nop`
  - **Reward**: `0.0` (`10 / 14` static checks passed, `4` failed, `0` Harbor exceptions, `0.02 s` verify time)

### Oracle Metrics & Headroom Table (All 25 Continuous SLAs)

| Scope | Current (val / ceil / headroom) | Quiet (val / ceil / headroom) | Transport mm (val / ceil / headroom) | Peak (val / ceil / headroom) | Burst (val / ceil / headroom) |
|---|---|---|---|---|---|
| **Reference** | `0.34546 / 0.44636` (+22.6%) | `0.09237 / 0.11260` (+18.0%) | `3.35016 / 4.27060` (+21.6%) | `0.26973 / 0.37367` (+27.8%) | `0.15492 / 0.19316` (+19.8%) |
| **Pickup** | `0.35385 / 0.46162` (+23.4%) | `0.09449 / 0.11541` (+18.1%) | `3.50031 / 4.44080` (+21.2%) | `0.27312 / 0.37480` (+27.1%) | `0.15358 / 0.20190` (+23.9%) |
| **Contact** | `0.36322 / 0.46840` (+22.4%) | `0.09121 / 0.11318` (+19.4%) | `3.59164 / 4.54740` (+21.0%) | `0.28140 / 0.37806` (+25.6%) | `0.16158 / 0.20790` (+22.3%) |
| **Noise** | `0.41405 / 0.53201` (+22.2%) | `0.12403 / 0.14657` (+15.4%) | `4.33680 / 5.40050` (+19.7%) | `0.26917 / 0.38378` (+29.9%) | `0.18462 / 0.23053` (+19.9%) |
| **Pooled** | `0.36914 / 0.47298` (+21.9%) | `0.10052 / 0.12089` (+16.9%) | `3.69473 / 4.62460` (+20.1%) | `0.27336 / 0.37432` (+27.0%) | `0.16367 / 0.20657` (+20.8%) |

- **Headroom range across all 25 SLAs**: **min `+15.38%`** (`Noise / Quiet`), **max `+29.86%`** (`Noise / Peak`), pooled **`+16.9%` to `+27.0%`** — every single continuous axis exceeds the `>= 15%` fair headroom requirement while strongly rejecting all 6 wrong controls.

## 5. Hygiene & Readiness Verdict

- Manual verification image `bmebench-b-bme-276-ieeetmi-enhancing-brain-source-rec:verify` removed; zero lingering `bme276` containers.
- `tasks/bme-276-ieeetmi-enhancing-brain-source-rec/tests/` contains only `head0.npz`, `head1.npz`, `NOTICE`, `test.sh`, `verify_grader.py`, and `verify_worker.py`.
- **Verdict**: `ready_for_c`.
