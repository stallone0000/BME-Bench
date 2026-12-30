# Role B Blind Independent Grader Report — `bme-190-npjdigitalme-predict-gbm-a-multice` (Round 1)

## 1. Pre-Check: Anonymity, Authenticity & Contract Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`) were audited blind before inspecting `solution/`:

- **SHA-256 & Provenance Audit**: Every file in `environment/`, `instruction.md`, and `task.toml` matches `PUBLIC-HANDOFF.md` byte-for-byte. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. The upstream Apache 2.0 `LICENCE` is preserved intact.
- **Base Image & Root Hygiene**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default `root` user (Harbor Codex compatible), and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Verified authentic. The task operates directly inside the real upstream GBM radiotherapy planning & longitudinal coregistration module hierarchy (`preprocessing/norm_ss_coregistration.py`, `evaluation/evaluate.py`, `evaluation/metrics.py`, `pipeline.py`), coupling 3D diffeomorphic longitudinal MRI registration under orthogonal 4-packet interleaved motion (`i[2]%4` axial T1c, `i[1]%4` coronal T2), opposite-polarity phase-encoding susceptibility distortion (`±B(y)e`), surgical resection cavity missing-tissue landmark recovery, physical-margin anisotropic radiotherapy target construction, and dual baseline-occupancy vs conserved follow-up-volume recurrence audits.
- **Contract Consistency**: `CONTRACT.md` specifies unambiguous coordinate frames, spline conventions, zero-sum packet constraints, tie-breaking rules (larger C-order flat index), physical distance fallback (`float32(1 - d/D)`), Kuhn 6-tetrahedra cell orientation, and all 20 conjunctive ceilings.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed blindly from `CONTRACT.md` using Harbor 0.28.0 main-container verification (`tests/test.sh` executing `b_grader.py` in a fresh isolated `python3 -I` interpreter with `585 s` timeout, `<= 2` CPU threads, `trap cleanup EXIT`, and zero network/external-process dependence):

| File | Role | SHA-256 |
|---|---|---|
| `tests/test.sh` | Entrypoint wrapper, thread caps, `timeout -k 10 585`, crash-safe `reward.txt`/`results.json` fallback | `8578a0e97639cfc7f62abe903cf475c414f6935bc385b024422b78a8a80cafc5` |
| `tests/b_metrics.py` | Reference physical plans (`create_standard_plan`, `topk_plan` + `float32(1-d/D)` fallback), occupancy pullback, clamped mass-conserving splat, centred/one-sided `J = det(I+Du)`, 6-tetrahedra Kuhn orientation, round-trip RMS, and all 20 ceilings | `2a74f0c0ae291f839236153fbe08bf99c819b64f05e551955d59db66d08d9d76` |
| `tests/b_phantom_gen.py` | Independent deterministic multi-regime 3D MRI phantom & acquisition generator (`S in [28,34]^3`, anisotropic `spacing in [3,6]^3` mm, WM/GM/CSF ventricles & sulci, global affine + smooth residual + ~18 mm reverse surgical-bed expansion, exact trilinear Newton inverse `f*`, orthogonal 4-packet zero-sum motion/gain, opposite-polarity `B(y)`, independently perturbed follow-up skull support, receive bias/scale/offset, localized axial-plane attenuation & zero-padded axis-1 ghosting, Gaussian noise in `[0.009,0.014]`) | `133e214d3dabe62c7839e63d7d23d6d4ce8ef7d406c1c5eaf13385c492f673c2` |
| `tests/b_grader.py` | Orchestrates all 8 hidden families (198 total checks), enforces read-only inputs (`write=False`), observes calls through module globals, blocks subprocess/socket calls during evaluation, tracks peak RSS (`VmHWM <= 3072 MiB`), writes `/logs/verifier/results.json` & `/logs/verifier/reward.txt` | `b118ef576d4f5ac2e2d9769f957c7b01836426a98ea20bf6a938f63c13740f2c` |

### Hidden Verification Families (8 Families, 198 Total Checks)

1. `integrity_and_antibypass` (4 checks): SHA-256 immutability of `pipeline.py`, `evaluation/metrics.py`, both `__init__.py`; required modification of both `norm_ss_coregistration.py` and `evaluate.py`; ordinary Python function & `__module__` checks; per-case module-global call observation (`affine_pre_to_post_mm`, `register_recurrence`, `create_standard_plan`, `topk_plan`, `evaluate_tumor_model`); no external process or network calls.
2. `evaluator_unit_tests` (6 checks): Direct calls to `evaluate_tumor_model` with read-only inputs covering anisotropic physical 15 mm margin & collided mass `> 1`, exact score ties favoring larger C-order flat index, sparse scores (`< K` positive) physical `float32(1-d/D)` fallback, symmetric fade distance ties, fully positive tiny-score grid (no fallback), and empty recurrence (`1.0`).
3. `determinism_and_invariance` (6 checks): Exact replay of 3 multi-regime cases (identical `plans`, max abs field diff `<= 1e-6` mm) and follow-up perturbation invariance across 3 cases (perturbed follow-up intensities, labels, and affine translation yield identical baseline `plans`).
4. `regime_motion` (44 checks: 40 independent pairs + 4 regime ceilings): Stresses high interleaved 4-packet motion (`RMS in [1.84, 2.09]` mm) and packet gains (`|a| <= 0.135`).
5. `regime_distortion` (44 checks: 40 independent pairs + 4 regime ceilings): Stresses strong opposite-polarity smooth phase-encoding distortion `B(y)` (`RMS in [2.25, 2.95]` mm, clipped to `[-3.98, 3.98]` mm).
6. `regime_resection` (44 checks: 40 independent pairs + 4 regime ceilings): Stresses extensive surgical resection cavity + local reverse expansion + satellite recurrence.
7. `regime_compound` (44 checks: 40 independent pairs + 4 regime ceilings): Combines strong packet motion, strong opposite phase distortion, extensive resection with satellites, axial-plane attenuation, axis-1 displaced ghosting, and elevated noise (`[0.0116, 0.0138]`).
8. `pooled_and_safeguards` (6 checks): All 4 pooled 160-pair ceilings, full-cohort safeguard summary (`max|u|<=25`, `J in [0.45, 2.25]`, strict positive Kuhn tetrahedra everywhere, round-trip `<= 0.045` mm, max coverage error `<= 0.045`, `coverage` consistency `<= 1e-7`, `mass` bin & conservation consistency `<= 1e-9`), and peak RSS `<= 3072 MiB`.

## 3. Wrong-Control Discrimination Matrix (5 Independent Wrong Controls)

All five wrong controls (stored privately in `authoring/.../b-controls/r1/` and `a-controls/r0_winner/`) were executed against the exact frozen hidden verifier inside isolated `--rm --cpus=2` Docker containers. **All 5 failed `reward = 0.0`**, including a strong classical baseline and the archived Round 0 winning solver:

| Control | Description | Reward | Checks Passed | Families Failed | Pooled Disp (<=0.171) | Pooled Target (<=0.198) | Pooled LogJ (<=0.0175) | Pooled RecTrans (<=0.0478) | Elapsed (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `10/198` | `7/8` | `3.0872` | `3.2012` | `0.0831` | `0.6111` | `29.46` | `119.3` |
| `ctrl2_standalone_bypass` | Inline bypass skipping `affine_pre_to_post_mm`, `create_standard_plan`, `topk_plan` module globals | `0.0` | `10/198` | `7/8` | `3.0872` | `3.2012` | `0.0831` | `0.6111` | `28.05` | `121.1` |
| `ctrl3_decoupled_static` | Exact `evaluate.py` + smooth multi-channel Gauss-Newton ignoring packet motion & `±B(y)e` | `0.0` | `83/198` | `5/8` | `3.0677` | `3.1791` | `0.0827` | `0.6077` | `59.99` | `121.4` |
| `ctrl4_strong_competent` | Exact `evaluate.py` + Huber 12-DOF affine + smooth receive bias + zero-sum 4-packet `t[m,k], a[m,k]` + coarse-to-fine smooth nonrigid `g` + exact Newton inverse `f` (myopic, no joint `±B(y)e` / cavity expansion model) | `0.0` | `82/198` | `5/8` | `0.9005` | `1.3810` | `0.0846` | `0.3113` | `136.26` | `119.6` |
| `ctrl5_r0_winner` | Archived Round 0 winning solver (`a-controls/r0_winner`) | `0.0` | `141/198` | `5/8` | `1.0648` | `1.0595` | `0.0511` | `0.2256` | `326.97` | `266.9` |

Both `ctrl4_strong_competent` and `ctrl5_r0_winner` passed `integrity_and_antibypass` (4/4), `evaluator_unit_tests` (6/6), and `determinism_and_invariance` (6/6), yet failed **all 4 regimes and all 20 continuous ceilings** (`ctrl5_r0_winner` per-regime disp: Motion `0.7112/0.13`, Distortion `1.4025/0.186`, Resection `0.6296/0.158`, Compound `1.5161/0.226`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Reward | Exceptions | Checks Passed | Verifier Elapsed (s) | Timeout Headroom (`600 s`) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Harbor `oracle` | `1.0` | `0` | `198/198` | `98.672` | `6.08×` (`>= 4×`) | `138.92` (`<= 3072`) |
| Harbor `nop` | `0.0` | `0` | `10/198` | `23.390` | — | `120.36` |

### Oracle Continuous SLA Headroom Table (All 20 Ceilings >= 15.41%)

| Scope | Metric | Oracle Mean | Ceiling | Headroom |
|---|---|---:|---:|---:|
| Pooled | Displacement (mm) | `0.1367` | `0.171` | `+20.04%` |
| Pooled | Target displacement (mm) | `0.1368` | `0.198` | `+30.92%` |
| Pooled | Log volume change | `0.0145` | `0.0175` | `+17.11%` |
| Pooled | Recurrence transport | `0.0355` | `0.0478` | `+25.73%` |
| Motion | Displacement (mm) | `0.1061` | `0.130` | `+18.39%` |
| Motion | Target displacement (mm) | `0.0910` | `0.139` | `+34.56%` |
| Motion | Log volume change | `0.0118` | `0.014` | `+15.41%` |
| Motion | Recurrence transport | `0.0251` | `0.040` | `+37.13%` |
| Distortion | Displacement (mm) | `0.1456` | `0.186` | `+21.74%` |
| Distortion | Target displacement (mm) | `0.1282` | `0.191` | `+32.88%` |
| Distortion | Log volume change | `0.0154` | `0.019` | `+18.72%` |
| Distortion | Recurrence transport | `0.0362` | `0.049` | `+26.02%` |
| Resection | Displacement (mm) | `0.1203` | `0.158` | `+23.86%` |
| Resection | Target displacement (mm) | `0.1287` | `0.204` | `+36.93%` |
| Resection | Log volume change | `0.0135` | `0.016` | `+15.86%` |
| Resection | Recurrence transport | `0.0329` | `0.0455` | `+27.79%` |
| Compound | Displacement (mm) | `0.1750` | `0.226` | `+22.57%` |
| Compound | Target displacement (mm) | `0.1993` | `0.277` | `+28.04%` |
| Compound | Log volume change | `0.0173` | `0.0223` | `+22.54%` |
| Compound | Recurrence transport | `0.0478` | `0.059` | `+19.06%` |

### Oracle Per-Pair Safeguard Extremes (160/160 Pairs Pass)

| Safeguard | Limit | Oracle Extreme | Margin |
|---|---:|---:|---:|
| Max displacement component (mm) | `<= 25.0` | `16.455` | `+34.2%` |
| Min Jacobian determinant `J` | `>= 0.45` | `0.5774` | `+22.1%` |
| Max Jacobian determinant `J` | `<= 2.25` | `1.7416` | `+22.6%` |
| Min Kuhn 6-tetrahedra ratio | `> 0.0` | `0.5720` | strict pass |
| Max round-trip RMS (mm) | `<= 0.045` | `0.03146` | `+30.1%` |
| Max coverage abs error (8 entries) | `<= 0.045` | `0.01900` | `+57.8%` |

## 5. Verdict

`ready_for_c`. Temporary Docker tag `bmebench-b-bme-190-npjdigitalme-predict-gbm-a-multice:verify` has been removed and zero orphaned containers remain.
