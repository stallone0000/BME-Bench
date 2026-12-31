# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-276-ieeetmi-enhancing-brain-source-rec` (Round 2)

**Verdict**: `ready_for_luna` | **Score**: `96 / 100` | **Defects**: `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026` (valid in `{2025, 2026}`), IEEE TMI 2026 (`DOI: 10.1109/tmi.2025.3594724`), official repository `https://github.com/marcomorik/3d-piunet`, `head_sha = 4545f5f50ab4e74ed6a87ea297cb952b88c0aead`.
- **Full-text artifacts on disk**:
  - `paper.pdf`: exists (8.5 MB, verified `PDF document, version 1.7, 13 page(s)`).
  - `paper.txt`: exists (**68,633 bytes**, well above the 14,000-char minimum).
  - `PROVENANCE.md`: maps Paper Sections II-A, III-A/B/C, IV-A/B/C/D, V-A–G, and Appendices A–B directly to exact upstream repository files and line ranges (`conditioning/EEG_forward_model.py`, `conditioning/utils.py`, `networks/unet.py`, `supervised_model.py`, `utils/data_utils.py`, `utils/metrics.py`, `evaluation_script.py`), and transparently documents the Round 1 & Round 2 synthetic acquisition/interference extensions.
- **Upstream checkout & critical-path integration**:
  - `upstream-repo/` exists with verified `git rev-parse HEAD == 4545f5f50ab4e74ed6a87ea297cb952b88c0aead` and 24 `.py` source files.
  - `environment/EEG_forward_model.py` directly integrates the vectorized block-weight physical inverse (`inverse_filter`, derived from `conditioning/utils.py:mkfilt_eloreta_v2`) and `EEGforward` (`forward_specific`, `pseudo_inv_specific`, `vector_to_volume`, `volume_to_vector`, `forward`) from `conditioning/EEG_forward_model.py`.
  - `environment/unet.py` directly integrates `QKVAttention` from `networks/unet.py` (lines 395–424), which the oracle invokes inside `SpatialBlock.forward` for posterior spatial aggregation.
  - `tests/head0.npz` (599 sites) and `tests/head1.npz` (531 sites) store real 61-channel dual-conductivity BEM lead fields and 14 mm lattice coordinates extracted from the upstream head models, with deterministic `(1980, 1, 1, 0, 0, 0)` zip timestamps and empty comments.
  - `tests/NOTICE` preserves both upstream BSD 3-Clause and nested MIT license notices outside `/workspace`.
  - Role B confirmed `standalone-bypass` fails (`reward = 0.0`, `29 / 55`).

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Grep audit confirmed **zero** paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo names, or upstream dataset/method identifiers (`morik`, `hashemi`, `muller`/`müller`, `haufe`, `nakajima`, `piunet`, `ieee`, `tmi`, `2411.00143`, `3594724`, `fsaverage`, `oas004`, `eloreta`, `things_eeg`). No task-root `README.md` exists.
- **Full task directory (`tasks/bme-276-ieeetmi-enhancing-brain-source-rec/**`)**:
  - Grep audit confirmed **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic BME computation**: Genuine two-stage volumetric 3D EEG source reconstruction on real dual-conductivity head BEM lead fields (`head0.npz`, `head1.npz`), combining physical eLORETA-style block-weighted inverse initialization, volumetric grid projection, and spatial refinement under unknown lead-field interpolation $\lambda \in [0, 1]$, unmarked cable reconnection (per-segment gains and post-amp cable pickup), intermittent train-coherent cortical background bursts sharing the same volume conductor, pre-amp reference noise, heteroscedastic sensor noise, and sparse multi-channel contact faults.
- **Dockerfile & runtime envelope**:
  - Uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`), no `docker-compose.yaml` (`gpus = 0`), runs 100% offline and deterministically (`repeat_session0_determinism = 0.0 <= 1e-7` nA·m).
  - Combined peak RSS = `1864.27 MiB <= 3072 MiB` (`<= 3 GiB`, `39.3%` headroom).

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Non-triviality & no recipe leakage**: The coupled inverse/blind-separation problem is neither self-fuzzable nor convex KKT; `environment/CONTRACT.md` specifies only the generative measurement physics, interfaces, hard bounds, metrics, and SLA ceilings without leaking closed-form solver recipes.
- **Oracle integrity (`solution/solve.sh`, `EEG_forward_model.inc`, `unet.inc`)**: Full code review confirmed zero cheating, zero `/tests/` access, zero hardcoded session metadata, pure signal-processing/statistical inference using `EEGforward` and `QKVAttention`.
- **Fairness & headroom**: All 25 continuous SLA ceilings in `verify_grader.py` match `CONTRACT.md` verbatim. Oracle achieves **min `+15.38%`** (`Noise_Quiet`), **max `+29.86%`** (`Noise_Peak`), and pooled **`+16.85%` to `+26.97%`** headroom (every axis `>= 15%`). Worker runtime is `57.02 s` vs `510 s` worker timeout (`600 s` Harbor timeout) — zero host-load flakiness.
- **Role B wrong-control discrimination (verified directly against `b-controls/r2/logs_*/results.json`)**:
  - `nop`: `reward = 0.0` (`10 / 14`)
  - `standalone-bypass`: `reward = 0.0` (`29 / 55`, caught by `features_non_trivial` + 0/25 SLAs)
  - `decoupled-static`: `reward = 0.0` (`29 / 55`)
  - `strong-competent-baseline`: `reward = 0.0` (`30 / 55`, passes all 30 interface/pipeline/bounds checks, fails 0/25 SLAs across all 5 scopes)
  - `r1-winner` (archived Round 1 winning strategy): `reward = 0.0` (`35 / 55`, passes Quiet ceilings only, fails all 20 Current/Transport/Peak/Burst SLAs across all 4 regimes + Pooled)
  - `strong-r1-plus-2step-pca` (Round 1 winner + 2-step per-train PCA burst projection): `reward = 0.0` (`30 / 55`, fails 0/25 SLAs across all 5 scopes)

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)

### Verified Harbor 0.28.0 Receipts
- **Oracle** (`synth/b-verify-jobs/bme-276-ieeetmi-enhancing-brain-source-rec-oracle`, trial `bme-276-ieeetmi-enhancing-brain__eGyWZHd`):
  - `verifier/reward.txt` = `1.0`, `result.json` `exception_info = null`, `n_errored_trials = 0`.
  - `verifier/results.json`: `55 / 55` passed across all 8 families (`static_interface`, `runtime_pipeline`, `physical_bounds_and_determinism`, `regime_reference`, `regime_pickup`, `regime_contact`, `regime_noise`, `pooled_sla`), `worker_wall_sec = 57.0227 s`, `total_wall_sec = 58.6171 s`, `combined_peak_rss_mib = 1864.27 MiB`, `repeat_session0_determinism = 0.0`, gathered norms `[0.350000, 1.650000]`.
- **Nop** (`synth/b-verify-jobs/bme-276-ieeetmi-enhancing-brain-source-rec-nop`, trial `bme-276-ieeetmi-enhancing-brain__5UDFr8A`):
  - `verifier/reward.txt` = `0.0`, `result.json` `exception_info = null`.
  - `verifier/results.json`: `10 / 14` passed, rejected cleanly on unchanged starter bodies and trivial signatures for both modules.

### Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Immutable prefix SHA-256 & marker lines (`verify_grader.py:EXPECTED_PREFIX`)**: Independently recomputed byte lengths, marker lines, and prefix/suffix SHA-256 digests on `environment/EEG_forward_model.py` (`len=3264`, line `78`, `e54dccef...`) and `environment/unet.py` (`len=1405`, line `40`, `0b33369c...`) — exact match.
2. **7-direction projected Wasserstein (`Transport`) & Quiet/Burst field metrics (`verify_grader.py:compute_session_metrics`)**: Verified exact mathematical equivalence with `CONTRACT.md` (unit-normalized 7 axes, voxel norms `a, b`, L1-normalized `p, q`, sorted `z = xyz @ d`, `sum(|cumsum(p - q)[:-1]| * diff(z)) / 7`; `Quiet` on `~is_burst` 240/60 events, `Burst` on `is_burst` 400/100 events evaluated against clean true `L` and `V = LX`).
3. **Runtime two-stage anti-bypass & immutability guards (`verify_worker.py`)**: Verified `wrapped_condition` and `wrapped_spatial_forward` enforce 1× execution per session, exact `features` object identity, Blake2b hash rejection of unchanged `volume`/`noise` or trivial containers (`_is_trivial_features`), hash rejection of `refined` matching input `volume` or any volume-shaped tensor inside `features` (`_collect_volume_hashes`), exact `volume_to_vector` gather equivalence, array/method immutability, `<= 2` torch threads, and strict stdout silence — all faithful to `CONTRACT.md`.

## 6. Final Verdict

Zero defects found across paper/repo grounding, anonymity, real-BME-systems authenticity, fairness, baseline discrimination, and Harbor 0.28.0 receipts. Approved as **`ready_for_luna`** with score **96 / 100**.
