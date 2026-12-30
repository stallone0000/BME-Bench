# Role B Blind Independent Verifier Report — `bme-230-naturemethod-squidiff-predicting-c`

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, calibrated, and froze the entire hidden verifier (`tasks/bme-230-naturemethod-squidiff-predicting-c/tests/`) reading ONLY agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or prior Role A tests.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**` (including `frozen.npz` zip timestamps `(1980, 1, 1, 0, 0, 0)` and member names), and all new `tests/**` files. Zero paper/author/venue/DOI/arXiv/GitHub/username/hostname/internal-path/mirror leaks found. All visible SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Real-BME-Systems Authenticity**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` as default root user. The workspace uses the real upstream conditional single-cell diffusion architecture (`MLPModel`, `EncoderMLPModel`, `GaussianDiffusion`, `ddim_reverse_sample`, `ddim_sample`) with trained frozen weights (`frozen.npz`), coupled to an exact Bayesian offline smoothing problem over a 31,944-state (`22 × 22 × 22 × 3`) coupled pooled-count factorial HMM. `CONTRACT.md` has zero ambiguities or contradictions.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Files**: [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/test.sh), [grader.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/grader.py), [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/worker.py), [workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/workloads.py).
- **Isolated Two-Process Verification**:
  - `grader.py` runs exclusively against immutable `/opt/panel/` reference modules to generate all hidden workloads, ground-truth trajectories, and float32-calibrated reference atlases; writes ONLY input batches to a `mktemp -d` directory cleaned via `trap cleanup EXIT`.
  - `worker.py` executes `/workspace/engine.py` in a single Python process (`timeout=530s`, `2` CPU threads) with non-invasive call hooks on `EncoderMLPModel.forward`, `MLPModel.forward`, `GaussianDiffusion.ddim_reverse_sample`, and `GaussianDiffusion.ddim_sample`, input SHA-256 immutability snapshots, determinism replay, and `ru_maxrss` peak memory tracking (`<= 3 GiB`).
- **26 Mandatory Hidden Checks Across 10 Verifier Families (6 Adversarial Assay Families + 4 Structural/SLA Families)**:
  1. `static_integrity` (4 checks): byte-for-byte identity of `engine.py` & `frozen.npz`; AST skeleton identity of `network.py` (outside `EncoderMLPModel.trajectory_codes` body) & `diffusion.py` (outside `GaussianDiffusion.atlas` and `GaussianDiffusion.resolve` bodies).
  2. `resource_budget` (2 checks): single-worker runtime `<= 530s` and peak RSS `<= 3072 MiB`.
  3. `boundary_invariants` (3 checks): `edge_min_dims` (`N=1, T=1, K=1`, `y=0`, non-absorbing phase 10), `edge_full_panel` (`N=2, T=2, K=24`, delta priors, low gain `1e-3`, high background `50.0`), `edge_determinism` (bit-exact repeatability + `resolve` input immutability).
  4. `capture_confounding` (2 regimes, `N=120, T=10`): `confound_switch`, `confound_reversal` (collinear lineage anchors, shifting/reversing mode-specific capture fractions).
  5. `partial_panel` (2 regimes, `N=120, T=10`): `panel_rotating` (`K=6`), `panel_sparse_unmeasured` (`K=5`, curved anchors, heavy unmeasured-gene scoring).
  6. `nonstationary_kinetics` (2 regimes, `N=120, T=10`): `kinetics_burst_pause` (mid-assay active acceleration pulse), `kinetics_bistable_arrest` (time-varying quiescent regression).
  7. `low_snr_background` (2 regimes, `N=120, T=10`): `low_snr_gain_dip` (sharp multi-visit gain blackouts requiring backward rescue), `high_background_drift` (rising ambient RNA contamination + heteroscedastic channel gains).
  8. `async_endpoint` (2 regimes, `N=120, T=10`): `async_entry_coupled` (well-specific staggered mid-trajectory priors), `endpoint_nonabsorbing` (high-phase entry + non-absorbing phase-10 dynamics).
  9. `multi_perturbation` (2 regimes, `N=120, T=10`): `stress_combo_shift` (joint kinetic pulse + switch shift + gain dip + rotating panel + non-absorbing endpoint), `stress_skewed_capture` (asymmetric rare-lineage capture).
  10. `pooled_sla` (5 checks): unweighted 12-regime mean limits on Expression, Phase, Activity, Capture, and State.
- **Anti-Bypass Enforcement**: Every edge case and regime verifies `encoder.forward` executed, `ddim_reverse_sample` executed compressed int64 indices `0..11`, `ddim_sample` executed compressed int64 indices `0..12`, `MLPModel.forward` executed original int64 times `40*(0..12)` with `z_mod`, and calibrated atlas matches `/opt/panel/` reference within `<= 0.0002`.

## 3. Discrimination Control Matrix (Private Controls in `b-controls/`)

All 5 wrong controls and our independent blind exact oracle were run end-to-end against `/tests/test.sh` inside `bmebench-b-bme-230-naturemethod-squidiff-predicting-c:verify` (`--cpus=2`, 2-thread BLAS/PyTorch):

| Candidate / Control | Reward | Pass / Total | Pooled E (`<=0.080`) | Pooled P (`<=0.390`) | Pooled A (`<=0.146`) | Pooled C (`<=0.0995`) | Pooled S (`<=1.31`) | Failure Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `blind_exact_oracle` (Role B independent) | **1.0** | **26/26** | **0.0602** | **0.2941** | **0.1105** | **0.0685** | **1.0987** | None (100% pass; `26.0s`, `550.7 MiB`) |
| `control_1_nop` (starter workspace) | **0.0** | 4/5 | — | — | — | — | — | Fails `worker_execution` (`NotImplementedError`) |
| `control_2_standalone_bypass` (no DDIM/enc + exact HMM) | **0.0** | 6/26 | — | — | — | — | — | Fails 3/3 boundary, 12/12 regimes (6/6 families), 5/5 pooled (hooks + atlas tolerance) |
| `control_3_decoupled_static` (prior capture + indep HMMs) | **0.0** | 9/26 | 0.2165 | 1.5336 | 0.2795 | 0.6666 | 8.6628 | Fails 12/12 regimes (6/6 families), 5/5 pooled SLAs |
| `control_4_strong_mfvi` (exact atlas + 20-sweep damped factorial HMM MFVI) | **0.0** | 11/26 | 0.0801 | 0.4579 | 0.1375 | 0.2396 | 2.1275 | **Strong competent baseline FAILS**: fails 11/12 regimes across **all 6** hidden families and **4/5** pooled SLAs (`E`, `P`, `C`, `S`) |
| `control_5_strong_fwd_exact` (exact atlas + exact 31,944-state forward-only filter) | **0.0** | 16/26 | 0.0921 | 0.4677 | 0.1942 | 0.1215 | 1.5760 | **Strong competent baseline FAILS**: fails 5/12 regimes across **3** hidden families and **5/5** pooled SLAs (`E`, `P`, `A`, `C`, `S`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `26/26` checks passed, `total_sec = 29.79s` (`worker_wall_sec = 26.02s`, `peak_rss_mib = 608.43 MiB`, Harbor total job time `44s`), `atlas_max_err <= 1.43e-6` (`<= 0.0002`).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `4/5` passed (`worker_execution` failed cleanly on `NotImplementedError`), `total_sec = 4.68s` (Harbor total job time `19s`).
- **Timeout Margin**: `verifier.timeout_sec = 600.0s` = **20.1×** oracle verify time (`29.79s`, far exceeding `>= 4×`).

### Oracle SLA Headroom Table (Native Harbor `oracle`)

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Max Regime Oracle | Per-Regime Limit | Per-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Expression | `0.060234` | `0.0800` | **+24.7%** | `0.076190` | `0.1060` | **+28.1%** |
| Phase | `0.294126` | `0.3900` | **+24.6%** | `0.350288` | `0.5250` | **+33.3%** |
| Activity | `0.110452` | `0.1460` | **+24.4%** | `0.130833` | `0.2010` | **+34.9%** |
| Capture | `0.068518` | `0.0995` | **+31.1%** | `0.100508` | `0.1690` | **+40.5%** |
| State | `1.098723` | `1.3100` | **+16.1%** | `1.220278` | `1.6000` | **+23.7%** |

Every continuous SLA meets `>= 15%` fair oracle headroom (`16.1%–31.1%` pooled, `23.7%–40.5%` per-regime), and the manual verify Docker image `bmebench-b-bme-230-naturemethod-squidiff-predicting-c:verify` has been removed with zero orphaned containers.
