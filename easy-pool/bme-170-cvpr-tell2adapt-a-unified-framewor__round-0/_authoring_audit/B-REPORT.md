# Role B Blind Independent Grader & Verification Report

- **Task ID**: `bme-170-cvpr-tell2adapt-a-unified-framewor`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`, CPU runtime `cpus=2`, `gpus=0`, `memory_mb=4096`)
- **Final Verdict**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

Audited exclusively from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to authoring `tests/` and before reading `solution/`:

- **Day-1 Anonymity & Provenance**: Zero leaks of seed paper title, authors, venue, DOI, arXiv ID, GitHub URLs, hostnames, usernames, or internal/mirror paths in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. Neutral third-party Apache-2.0 attribution (`LICENSE`, `NOTICE`) is intact.
- **Docker Base & User**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64` and retains default `root` user (required by Harbor Codex).
- **Real-BME-Systems Authenticity**: Authentic biomedical imaging adaptation task extending the upstream-derived `ComponentRefiner` (`component.py` + `cardiac.json` Beta priors + `cine.py` driver) with cyclic short-axis LV component association (`associate`) and nested endocardial/epicardial polar contour delineation (`delineate`).
- **Contract Clarity**: `CONTRACT.md` specifies exact array types/shapes/coordinates, hard geometric bounds (`r_in >= 3`, `r_out <= 33`, `r_out - r_in >= 1.5`, `|dr| <= 4`, image border containment), exact float64 periodic linear rasterization, all 5 continuous/discrete clinical metrics, the 12-regime (11×36 + 1×72 = 468 cines) unweighted aggregation protocol, and exact acceptance limits without ambiguity.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files created under `tasks/bme-170-cvpr-tell2adapt-a-unified-framewor/tests/`:
- `tests/test.sh` (`chmod +x`): Isolated main-container verifier entry point (`mktemp -d` + `trap cleanup EXIT`, single-threaded BLAS/OMP, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- `tests/grade.py`: Deterministic blind synthetic cardiac MR cine generator, exact `CONTRACT.md` hard-geometry/rasterization/5-metric evaluator, and adversarial contract test suite.
- `tests/canonical/{cine.py,cardiac.json}`: Immutable canonical driver and Beta priors copied into an isolated temp directory alongside *only* the submitted `/workspace/component.py`.

### Verification Families (27 Top-Level Cases, 484 Freshly Generated Cines)

1. **`integrity` (2 cases)**: Exact SHA-256 verification of `/workspace/cine.py`, `/workspace/cardiac.json`, and the read-only prefix of `/workspace/component.py` up to `# === CINE EXTENSION ===`; isolated standalone import of `component.py` without `/workspace` on `sys.path`.
2. **`anti_bypass` (1 case)**: Instruments `ComponentRefiner.refine`, `associate`, and `delineate` to prove all `T` frames execute through the upstream `ComponentRefiner.refine` pipeline; also probes `associate` with swapped candidate ordering to reject hardcoded indices.
3. **`readonly_inputs` (1 case, 3 cines)**: Passes read-only arrays (`writeable = False`) to `cine.reconstruct` and verifies zero mutation via SHA-256 byte checks.
4. **`determinism_stateless` (1 case, 4 cines × 2 orders)**: Executes forward `[A,B,C,D]` vs reversed `[D,C,B,A]` and asserts bit-identical `centers` and `radii`.
5. **`boundary_extremes` (8 cases, 8 cines)**: Tests contract corners (`T=10, 64×64, s=1.2, dt=0.04`; `T=18, 192×192, s=2.0, dt=0.11`; `64×192`; `192×64`; 3 candidates with mimic favored at `t=0`; ~5.3 px centroid shift `<= 6.0`; near-border clearance; ~2.0 px thin wall).
6. **`resource_budget` (1 case)**: Enforces peak RSS `<= 3072 MiB` (`3 GiB`).
7. **12 Acceptance Regimes + Pooled SLA (13 cases, 468 independent cines)**:
   - `baseline_clean_shift` (36): Moderate Rician noise, mild bias field, blurred ~0.9 px PSF, arc/phase-correlated label/confidence offsets.
   - `mimic_pulsating_cavity` (36): Pulsating adjacent cavity (100% >=2 candidates, 33% 3 candidates) with individual frames (20–30%) favoring mimic in `log_score`.
   - `acquisition_replica_ghost` (36): Phase-encode shifted ghost replica cavity+wall (100% >=2 candidates, 31% 3 candidates).
   - `prominent_papillary` (36): Large dark myocardium-intensity intra-cavity papillary bundles near endocardium (must remain inside LV pool).
   - `epicardial_fat_rim` (36): Bright epicardial fat crescent immediately outside myocardium + outward-biased coarse labels.
   - `local_contrast_dropout` (36): Vanishing epicardial contrast arc (35°–55°) plus occasional transient endocardial contrast dip.
   - `focal_wall_thinning` (36): Localized thin myocardial sector (~2.2–3.2 px) with regional hypokinesia masked by thicker coarse labels.
   - `strong_bias_field` (36): Strong multiplicative 2D B1 gain gradient (±32–48%) with temporal drift.
   - `high_noise_blur` (36): Elevated Rician noise (`sigma=8.5..11.8`) and PSF blur (`sigma=0.98..1.20 px`).
   - `corrupted_priors_confidence` (36): Severe arc/phase-correlated label shifts (2.3–3.6 px), decoupled confidence maps, excess & low confidence excursions.
   - `rapid_motion_nonuniform` (36): Fast heart rate (`dt=0.04..0.065`, `T=14..18`), large periodic translation, asymmetric contraction.
   - `combined_stress_multi_artifact` (72 — highest-variance regime): Random 2–3 simultaneous stressors per cine.

*Note on Post-Blind Calibration*: On the initial blind Harbor oracle run, the oracle passed 4/5 pooled metrics (`lv_loss=0.00816`, `wall_loss=0.01516`, `wall_surf_mm=0.1066`, `sector_thick_mm=0.2096`) and all 6 hard contract families, revealing two subtle bugs in our blind generator: (1) an overly sharp `k=3` synthetic cardiac harmonic (`+0.14 sin(2t) + 0.03 sin(3t)`) that penalized smooth periodic regularizers on `area_rate` even with 0.05 px radius error, and (2) 2 of 36 cines in `corrupted_priors_confidence` where the mimic accidentally outscored the true LV over the entire cycle (`+40.9` vs `+33.7`). Both generator bugs were corrected (`+0.065 sin(2t) - 0.025 cos(2t)` physiological wave and verified cycle-level mimic identifiability) without relaxing any `CONTRACT.md` limit, after which all wrong controls and Harbor baselines were re-verified cleanly.

---

## 3. Independent Wrong-Control Matrix (`b-controls/`)

All controls were executed through `/tests/test.sh` inside Docker (`--cpus=2 --memory=4g --network=none`):

| Control | Description | Reward | Passed / Total | Pooled `lv` (<=0.01355) | Pooled `wall` (<=0.0269) | Pooled `surf` (<=0.226) | Pooled `area_rate` (<=0.128) | Pooled `thick` (<=0.408) | Failed Regimes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter `component.py` | **0.0** | 3 / 4 | — | — | — | — | — | Aborted (`NotImplementedError`) |
| `ctrl2_standalone_bypass` | Hardcoded candidate 0 + constant circles | **0.0** | 12 / 27 | 0.17347 | 0.38549 | 2.4543 | 1.5497 | 1.6633 | **12 / 12** (+ `anti_bypass`, `boundary`) |
| `ctrl3_decoupled_perframe` | Per-frame `argmax(log_score)` + coarse label rays | **0.0** | 12 / 27 | inf | inf | inf | inf | inf | **12 / 12** (+ `anti_bypass` assoc) |
| `ctrl4_strong_competent_baseline` | **Cyclic Viterbi (100% assoc)** + strong per-frame polar gradient/confidence + periodic angular smoothing + hard-geom projection | **0.0** | 14 / 27 | **0.01784** (FAIL) | **0.05177** (FAIL) | **0.3756** (FAIL) | **0.2270** (FAIL) | **0.7408** (FAIL) | **12 / 12** |
| `ctrl5_strong_spatiotemp_classical` | **Cyclic Viterbi (100% assoc)** + polar gradient/confidence + angular & **periodic temporal FFT smoothing** | **0.0** | 14 / 27 | **0.01669** (FAIL) | **0.04952** (FAIL) | **0.3587** (FAIL) | **0.1526** (FAIL) | **0.7052** (FAIL) | **12 / 12** |
| `ctrl6_integrity_tamper` | Modified pre-extension preamble in `component.py` | **0.0** | 1 / 2 | — | — | — | — | — | Aborted (`component_preamble_modified`) |

All 6 wrong controls (including two strong competent classical baselines with 100% association accuracy) score `0.0` overall, failing all 5 pooled continuous metrics and 12/12 regimes.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, `0` Harbor exceptions, `27/27` checks passed, `oracle_verify_sec = 109.031 s` (Harbor job total `2m 04s`, `verifier.timeout_sec = 600.0 s` = **5.5×** verify time), `peak_rss = 142.7 MB` (`<= 3072 MB`).
- **Harbor `nop`**: `reward = 0.0`, `0` Harbor exceptions, `3/4` checks (`NotImplementedError`), `verify_sec = 0.315 s` (Harbor job total `16s`).

### Pooled Oracle vs Strong Baseline vs Contract Limits

| Metric | Contract Limit | Oracle | Oracle Headroom | `ctrl4` Strong Baseline | `ctrl5` Spatiotemp Classical |
|---|---:|---:|---:|---:|---:|
| `lv_loss` | 0.01355 | 0.00725 | **+46.5%** | 0.01784 (FAIL) | 0.01669 (FAIL) |
| `wall_loss` | 0.02690 | 0.01398 | **+48.0%** | 0.05177 (FAIL) | 0.04952 (FAIL) |
| `wall_surf_mm` | 0.22600 | 0.09790 | **+56.7%** | 0.37560 (FAIL) | 0.35870 (FAIL) |
| `area_rate` | 0.12800 | 0.05015 | **+60.8%** | 0.22700 (FAIL) | 0.15260 (FAIL) |
| `sector_thick_mm` | 0.40800 | 0.20809 | **+49.0%** | 0.74080 (FAIL) | 0.70520 (FAIL) |

### Per-Regime Oracle Performance (All 12 Regimes Pass with >= 35.8% Headroom)

| Regime | N | `lv_loss` (<=0.0236) | `wall_loss` (<=0.0365) | `wall_surf_mm` (<=0.316) | `area_rate` (<=0.201) | `sector_thick_mm` (<=0.650) | Min Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_clean_shift` | 36 | 0.0065 | 0.0108 | 0.078 | 0.040 | 0.163 | +70.3% |
| `mimic_pulsating_cavity` | 36 | 0.0060 | 0.0108 | 0.078 | 0.040 | 0.151 | +70.4% |
| `acquisition_replica_ghost` | 36 | 0.0064 | 0.0108 | 0.077 | 0.042 | 0.145 | +70.5% |
| `prominent_papillary` | 36 | 0.0093 | 0.0125 | 0.092 | 0.063 | 0.240 | +60.6% |
| `epicardial_fat_rim` | 36 | 0.0075 | 0.0234 | 0.159 | 0.052 | 0.347 | +35.8% |
| `local_contrast_dropout` | 36 | 0.0056 | 0.0133 | 0.092 | 0.040 | 0.194 | +63.6% |
| `focal_wall_thinning` | 36 | 0.0078 | 0.0153 | 0.100 | 0.043 | 0.225 | +58.2% |
| `strong_bias_field` | 36 | 0.0078 | 0.0122 | 0.087 | 0.050 | 0.163 | +66.5% |
| `high_noise_blur` | 36 | 0.0086 | 0.0169 | 0.120 | 0.078 | 0.241 | +53.7% |
| `corrupted_priors_confidence` | 36 | 0.0064 | 0.0109 | 0.079 | 0.045 | 0.166 | +70.0% |
| `rapid_motion_nonuniform` | 36 | 0.0065 | 0.0117 | 0.080 | 0.049 | 0.159 | +68.0% |
| `combined_stress_multi_artifact` | 72 | 0.0086 | 0.0191 | 0.133 | 0.060 | 0.302 | +47.6% |

---

## 5. Docker Hygiene

Temporary verification image `bmebench-b-bme-170-cvpr-tell2adapt-a-unified-framewor:verify` was removed via `docker rmi -f` after all control runs. Zero stray Docker containers or images remain.
