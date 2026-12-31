# Role B Independent Blind Verification Report · Round 1

- **Task ID**: `bme-297-miccai-pulmonary-embolism-risk-str`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (CPU-only, `linux/arm64`)
- **Decision**: `ready_for_c`

---

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited strictly prior to any inspection of `solution/` or private Role A artifacts:

- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 9 SHA-256 digests match `PUBLIC-HANDOFF.md` exactly.
- **Container & Harbor Compliance**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and uses Harbor 0.28.0 main-container `/tests/test.sh` architecture (no `tests/Dockerfile`).
- **Real-BME-Systems Authenticity**: Verified genuine upstream biomedical vascular-graph package (`vn_g.py` line-graph transform + virtual-node `Fusion`, `scores.py` `qanadli` territorial first-obstruction traversal + `mastora` central/peripheral/global anatomical grading, `pipeline.py` driver) coupled to a dual-pass pulmonary angiography inverse problem (block-rigid respiratory motion under stationary scanner-space dark/bright band shadows, transient contrast dilution, local enhancement drift, asymmetric axial PSF deconvolution, streaks, and severe single-pass dropout).
- **Contract Clarity**: `environment/CONTRACT.md` specifies coordinates, sign conventions (`4+j+d`, delayed sampling at `clip(k-d, 0, 39)`), PSF truncation and nearest-end continuation, blood fusion, attenuation physics, volume/index definitions, regime weights (`1792, 896, 896, 896` with equal-regime pooling), and all 30 acceptance ceilings unambiguously.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented cleanly from scratch in 4 files under `tasks/bme-297-miccai-pulmonary-embolism-risk-str/tests/`:

- `test.sh`: Isolated bash entrypoint with `trap cleanup EXIT`, 2-thread caps, 540 s Python worker timeout, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission on crash/timeout.
- `integrity.py`: Byte-for-byte SHA-256 verification of `pipeline.py` and fixed prefixes of `vn_g.py` / `scores.py` through `# EXTEND BELOW\n`, Python AST-normalized non-stub verification, clean-compile (`dont_inherit=True`) bytecode/constant/threshold/enum fingerprinting both pre- and post-evaluation, live anti-bypass spy confirming `pipeline.solve` invokes `vn_g.Fusion.forward`, `vn_g.register`, and `scores.recover`, plus independent pure-NumPy/Python reference implementations of block rigidity, volumetry, Qanadli, Mastora, and all 6 losses.
- `phantom_gen.py`: Fast vectorized independent synthetic pulmonary arterial tree generator strictly within `CONTRACT.md`'s Observation Envelope, using independent seeds (`900001`, `910001..910010`, `920000..920011`, `1100000..`, `2200000..`, `3300000..`, `4400000..`) and exact 40×40 nearest-end PSF matrix multiplication.
- `verify_main.py`: Orchestrates **8 distinct hidden verification families** (**107 mandatory checks** across **4,503 freshly generated trees**) and enforces 3 GiB peak RSS and 540 s wall-time budgets:

| # | Hidden Family | Checks | Scope & Adversarial Coverage |
|---|---|---:|---|
| 1 | `integrity_and_antibypass` | 36 | Driver/prefix SHA-256, AST non-stub edits, pre-eval bytecode/binding/threshold snapshots, live Fusion/register/recover execution spy |
| 2 | `invariance_and_equivariance` | 5 | 12 diverse trees tested for reverse-order determinism (`d` exact, `f <= 1e-12`), row-permutation + parent-remapping equivariance (`d` exact, `f <= 1e-5 + 1e-5*|orig|`), input immutability |
| 3 | `boundary_and_validity` | 10 | Min (`E=23`, `spacing=0.6`, `psf=0.68`) & max (`E=33`, `spacing=1.2`, `psf=1.80`) trees, extreme asymmetric PSF (`[0.68, 1.80]` & `[1.80, 0.68]`), all-patent with heavy shadows, complete occlusions (`F=1.0`), 100% single-pass NaN dropout (pass 0 & pass 1), extreme `±3` shifts, negative transit with positive fused blood |
| 4 | `regime_1_paired_shadows` | 7 | 1,792 unseen trees with strong paired scanner-space dark/bright bands (`D, U, S, V, I, B` + per-case validity/rigidity/volume/indices) |
| 5 | `regime_2_low_bolus_mixing` | 7 | 896 unseen trees with low bolus enhancement, stronger longitudinal drift, and high transient dilution |
| 6 | `regime_3_fragmentation_asymmetric_psf` | 7 | 896 unseen trees with frequent separated 2-cast deposits and asymmetric axial PSF (`[0.68..0.98]` vs `[1.40..1.80]`) |
| 7 | `regime_4_motion_uncertainty_dropout` | 7 | 896 unseen trees with broader shifts, higher wall noise, heavier blur, streaks, and severe single-pass dropout |
| 8 | `pooled_and_resource_budget` | 28 | Equal-regime pooled 6-axis SLA, non-triviality (nonzero shift & positive occupancy), post-eval runtime binding integrity, peak RSS `<= 3,145,728 KiB`, wall time `<= 540 s` |

---

## 3. Mandatory Discrimination Controls Matrix (Frozen Verifier)

All 6 wrong controls (stored privately in `b-controls/r1/`) were evaluated inside Docker (`--cpus=2`, thread-capped) against the exact frozen `tests/` suite:

| Control | Description | Reward | Checks Passed | Failed Families / Axes | Elapsed (s) |
|---|---|---:|---:|---|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `78 / 107` | Integrity (2 stub checks), non-triviality (2), all 4 regimes + pooled (25/30 axes: `D, U, V, I, B`) | `28.2` |
| `ctrl2_bypass` | Monkeypatched `pipeline.py`, `DEGREE_THRESHOLDS`, `qanadli` | `0.0` | `71 / 107` | Integrity (3 tamper checks), all 4 regimes + pooled (30/30 axes) | `19.2` |
| `ctrl3_decoupled_naive` | Raw HU+radius block matching; naive per-vessel min-pass inversion (no shadow removal, no PSF deconv) | `0.0` | `77 / 107` | All 4 regimes + pooled (`30 / 30` continuous axes failed) | `33.5` |
| `ctrl4_strong_competent` | Independent classical baseline: ray-binned median shadow + gain fit, Huber block registration, linear baseline drift, weighted NNLS Tikhonov deconvolution + thresholding | `0.0` | `78 / 107` | All 4 regimes + pooled (`29 / 30` continuous axes failed; only `R4 U` passed) | `159.4` |
| `ctrl5_r0_winner` | Archived Round 0 winning strategy (`r0_winner`) | `0.0` | `77 / 107` | All 4 regimes + pooled (`30 / 30` continuous axes failed) | `331.7` |
| `ctrl6_upgraded_r0` | Frontier-upgraded Round 0 winner with half-mm ray-grid cleaning + 2nd residual cast fit | `0.0` | `100 / 107` | All 4 regimes + pooled (`7 / 30` axes failed: `R1 D`, `R1 S`, `R1 I`, `R2 S`, `R3 S`, `R4 S`, `Pooled S`) | `262.1` |

### Selected Pooled Loss Comparison (Oracle vs Strong Controls vs Ceilings)

| Candidate | Pooled D (`<=0.184`) | Pooled U (`<=0.00980`) | Pooled S (`<=0.000850`) | Pooled V (`<=0.176`) | Pooled I (`<=0.0391`) | Pooled B (`<=0.0124`) | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (`solution/solve.sh`)** | **0.15051** | **0.007887** | **0.0007020** | **0.13484** | **0.03222** | **0.009677** | **1.0** |
| `ctrl6_upgraded_r0` | 0.17296 | 0.007232 | 0.001273 (F) | 0.11355 | 0.03404 | 0.01184 | 0.0 |
| `ctrl4_strong_competent` | 0.26418 (F) | 0.01097 (F) | 0.02854 (F) | 0.56578 (F) | 0.19011 (F) | 0.06151 (F) | 0.0 |
| `ctrl5_r0_winner` | 0.73785 (F) | 0.01963 (F) | 0.03688 (F) | 0.80390 (F) | 0.24279 (F) | 0.03308 (F) | 0.0 |
| `ctrl3_decoupled_naive` | 0.97563 (F) | 0.01134 (F) | 0.04973 (F) | 0.94650 (F) | 0.21746 (F) | 0.03680 (F) | 0.0 |
| `ctrl1_nop` | 1.78980 (F) | 0.04841 (F) | 0.00000 | 1.06080 (F) | 0.31145 (F) | 0.01966 (F) | 0.0 |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:

- **Harbor `oracle`** (`bme-297-miccai-pulmonary-embolism-risk-str-oracle`):
  - `reward.txt`: **`1.0`** (`107 / 107` checks passed, `0` Harbor exceptions)
  - Total Harbor job time: **`48 s`**; Python worker verify time: **`29.678 s`** (**`20.2×`** headroom vs `verifier.timeout_sec = 600 s`, **`18.2×`** vs `540 s` worker cap)
  - Peak worker RSS: **`561,340 KiB`** (`548.2 MiB`, **`5.6×`** under `3,145,728 KiB` limit)
- **Harbor `nop`** (`bme-297-miccai-pulmonary-embolism-risk-str-nop`):
  - `reward.txt`: **`0.0`** (`78 / 107` checks passed, `29` failed, `0` Harbor exceptions)
  - Total Harbor job time: **`32 s`**; Python worker verify time: **`12.493 s`**; Peak worker RSS: **`523,684 KiB`**

### Exact Oracle Metrics & Fair Headroom Table (Harbor `oracle` Run)

All 30 continuous metrics clear the `>= 15%` headroom requirement (range **`15.78% – 27.75%`**, all 6 pooled axes **`17.42% – 23.39%`**):

| Group | D (headroom) | U (headroom) | S (headroom) | V (headroom) | I (headroom) | B (headroom) |
|---|---|---|---|---|---|---|
| **Regime 1** | `0.12043` (+15.8%) | `0.004042` (+22.9%) | `0.0004772` (+21.8%) | `0.06384` (+24.9%) | `0.02086` (+17.2%) | `0.005719` (+25.9%) |
| **Regime 2** | `0.15392` (+17.7%) | `0.007790` (+20.6%) | `0.0006500` (+18.4%) | `0.13680` (+23.1%) | `0.03233` (+22.1%) | `0.008883` (+21.7%) |
| **Regime 3** | `0.12924` (+19.7%) | `0.010316` (+23.0%) | `0.0008224` (+18.6%) | `0.17340` (+27.8%) | `0.03678` (+17.5%) | `0.013161` (+23.0%) |
| **Regime 4** | `0.19845` (+21.2%) | `0.009399` (+20.0%) | `0.0008581` (+17.1%) | `0.16532` (+21.6%) | `0.03890` (+18.6%) | `0.010945` (+25.0%) |
| **Pooled** | **`0.15051` (+18.2%)** | **`0.007887` (+19.5%)** | **`0.0007020` (+17.4%)** | **`0.13484` (+23.4%)** | **`0.03222` (+17.6%)** | **`0.009677` (+22.0%)** |

Temporary verification image `bmebench-b-bme-297-miccai-pulmonary-embolism-risk-str:verify` was removed after control runs and zero stray containers or files remain.
