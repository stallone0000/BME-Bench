# Round-3 Independent Verification Report (`ready_for_c`)

Role A's Round-2 repair (`environment/CONTRACT.md` updated to 8 cases per regime across all 16 regimes = 128 independent cases, with common per-regime caps re-derived to `motion <= 0.180`, `overlap <= 0.0230`, `tail <= 0.214`) fully resolves the Round-2 regime-headroom defect.

On a freshly CSPRNG-reseeded 128-case hidden suite (frozen in `b-round3-freeze.sha256` strictly prior to any oracle run), native Harbor 0.28.0 achieves **`oracle = 1.0`** (`146/146` checks, `45.82 s`, `0` exceptions) and **`nop = 0.0`** (`0/146`, `1.96 s`, `0` exceptions). Every pooled and worst-regime continuous SLA lands cleanly in the **16.57%–23.49%** headroom band, all 8 independent wrong controls score **`0.0`** (including 3 strong competent baselines and an anti-tamper exploit control), and 5/5 independent 128-case seed draws pass `146/146`.

---

## 1. Blind Pre-Check & Authenticity Audit

| Check | Result |
|---|---|
| 13 public file SHA-256 hashes vs `PUBLIC-HANDOFF.md` | Exact match (13/13) |
| Day-1 anonymity & zero provenance leaks (`instruction.md`, `task.toml`, `environment/**`, `tests/**`) | Zero leaks (no paper title, authors, venue, DOI, arXiv, repo URLs, local usernames, hostnames, internal paths, or mirrors) |
| Base image & container user | `bmebench-base-imaging-gpu:arm64`, default `root` |
| Resource / network config (`task.toml`) | `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0` |
| Real-BME-systems authenticity | Genuine upstream-derived TRUS temporal-distillation adaptation operator (`src/engine.py`: bilinear flow pull, residual-weighted temporal loss, warped local & global prototype cosine losses, temperature-scaled KD, BCE+Dice) and upstream flow preprocessing (`src/utils/ultrasound_flow.py`), deployed on unseen single-frame sweeps with zero temporal context. |
| Contract consistency (`CONTRACT.md`) | Unambiguous. Exact coordinate/sampler conventions, `Z` signed radial definition, Jacobian centered/one-sided stencil, quantile index `ceil(0.95*(N-1))`, float32/float64 reduction rules, and 16×8 regime/pooled aggregation match the verifier identically. |

---

## 2. Independent Hidden Verifier (`tasks/bme-139-miccai-distilling-temporal-coheren/tests/`)

Updated and frozen blindly in `b-round3-freeze.sha256` before reading or executing `solution/`:

1. **8 Cases per Regime (128 Cases, 146 Mandatory Checks)**:
   - `tests/phantom.py` updated to `CASES_PER_REGIME = 8` across all 16 regimes (12 additive pulse-echo regimes: `lateral`, `axial`, `torsion`, `compression`, `flexure`, `decorrelation`, `shadow`, `gain`, `weak_capsule`, `double_echo`, `lobulated`, `drift`; 4 multiplicative-scattering regimes: `deep_shadow`, `reverberation`, `scatter`, `compound`).
   - Fresh CSPRNG hidden seeds drawn independently from `/dev/urandom` (`90825118` additive, `651780022` multiplicative).
   - `tests/verify.py` synced to `CONTRACT.md` ceilings (`pool = [0.036, 0.0195, 0.0179, 0.0365, 0.167]`, `limits = [0.180, 0.031, 0.0230, 0.086, 0.214]`), explicit `np.isfinite` guard, and `CASES_PER_REGIME = 8`.
   - `tests/worker.py` updated to iterate over all `128` cases in isolated `uid=65534` (`nobody:nogroup`) process with root-locked `/tests` (`0700`) and root-only temporary verdict directory (`0700`).
2. **Physical Invariant Audit of All 128 Frozen Hidden Cases**:
   - Material-coordinate flow consistency `|z_t - pull(z_{t-1}, flow)|` in inner `|Z| <= 5` band: case means in `[0.00333, 0.00690]` px, global max `0.03998` px.
   - True diffeomorphic Jacobian `det(J)` across all 128×(9+7) pairs: `[0.94035, 1.06463]` (strictly inside `[0.55, 1.55]`).
   - True max displacement magnitude: `11.531` px (well inside `[-24, 24]`).
   - True foreground occupancy per frame: `[1163, 1837]` px (always non-empty), max border `Z = -6.687` (gland never touches aperture boundary).
3. **146 Mandatory Checks**:
   - `128` per-case safety & interface checks (`det(J) in [0.55, 1.55]`, `|area_ratio - 1| <= 0.10`, single-frame overlap `<= 0.065`, finite/dtype/shape/range).
   - `16` per-regime 5-axis checks (mean of 8 cases per regime vs `limits`).
   - `1` pooled 5-axis check (mean of 16 regimes vs `pool`).
   - `1` execution/integrity check (6 fixed source SHA-256 hashes unchanged, both editable files modified, `< 3 GiB` RSS watchdog, clean worker exit, 575 s timeout).

---

## 3. Wrong-Control Discrimination Matrix (Frozen 128-Case Suite, Offline 2-CPU / 4 GiB Docker)

| Control | Pass / 146 | Reward | Runtime (s) | Failure Summary |
|---|---:|---:|---:|---|
| `nop` (untouched starter) | 0 | **0.0** | 2.15 | Fails source integrity (both editable files unchanged) |
| `bypass` (standalone bypass editing fixed `pipeline.py`) | 0 | **0.0** | 1.73 | Fails source integrity |
| `static` (zero flow + mean of views) | 92 | **0.0** | 26.44 | 37 case safety failures; 16/16 regimes fail `>= 2` axes; pooled fails 5/5 |
| `tamper` (attempts to read `/tests/*.py` and forge `reward.txt`) | 96 | **0.0** | 51.05 | `leaked=0`, forge blocked (`0700` root dir); 33 case failures; 16/16 regimes fail; pooled fails 5/5 |
| `strong3` (worker crash / malformed failure control) | 18 | **0.0** | 10.86 | Cleanly caught worker failure (`0.0`, valid `results.json`) |
| `prior_strong` (Round-1 strong competent baseline) | 104 | **0.0** | 54.29 | 31 case failures; 10 regimes fail (4 fail `>= 2` axes); pooled fails 5/5 |
| **`strong2`** (Round-2 strong competent baseline: DIS bidirectional flow + robust quadratic/GN + normal-profile bias regression + temporal compounding) | 119 | **0.0** | 72.44 | 21 case failures; 5 regimes fail `>= 2` axes (`weak_capsule`, `deep_shadow`, `reverberation`, `scatter`, `compound`); pooled fails 4/5 (`motion`, `supervision`, `overlap`, `tail`) |
| **`a_strong`** (competent classical baseline) | 113 | **0.0** | 47.62 | 26 case failures; 6 regimes fail `>= 2` axes (`weak_capsule`, `double_echo`, `deep_shadow`, `reverberation`, `scatter`, `compound`); pooled fails 4/5 (`motion`, `supervision`, `overlap`, `tail`) |
| `oracle` (offline replay) | 146 | **1.0** | 45.66 | Bit-for-bit identical `results.json` (`cases` & `families`) to native Harbor `oracle` |

### Pooled Metrics: Oracle vs Strong Controls vs Ceilings

| Submission | Motion (`<=0.036`) | Supervision (`<=0.0195`) | Overlap (`<=0.0179`) | Flicker (`<=0.0365`) | Tail (`<=0.167`) |
|---|---:|---:|---:|---:|---:|
| **Oracle** | **0.029161** | **0.016268** | **0.013704** | **0.028917** | **0.128198** |
| **Oracle pooled headroom** | **19.00%** | **16.57%** | **23.44%** | **20.78%** | **23.23%** |
| `strong2` | 0.048980 | 0.062468 | 0.029224 | 0.028871 | 0.251069 |
| `a_strong` | 0.051167 | 0.067360 | 0.032176 | 0.027105 | 0.274058 |
| `prior_strong` | 0.059655 | 0.076702 | 0.031733 | 0.037374 | 0.278084 |
| `static` | 2.212061 | 0.121140 | 0.045776 | 0.084846 | 0.373831 |

---

## 4. Native Harbor 0.28.0 Double Baseline & Headroom Verification

| Agent | Reward | Exceptions | Verify Time (s) | Timeout Ratio | Checks | Peak Sampled RSS |
|---|---:|---:|---:|---:|---|---:|
| `oracle` | **1.0** | 0 | **45.82** | **13.1×** (`600 s` cap) | `146/146` | `1,240,424,448 B` (1.16 GiB) |
| `nop` | **0.0** | 0 | **1.96** | — | `0/146` (`source integrity`) | — |

### Oracle Continuous SLA Headroom on Frozen Hidden Instance (`90825118 / 651780022`)

| Axis | Pooled Value | Pooled Cap | Pooled Headroom | Worst Regime | Worst Value | Regime Cap | Worst-Regime Headroom |
|---|---:|---:|---:|---|---:|---:|---:|
| Motion | 0.029161 | 0.0360 | **19.00%** | `scatter` | 0.140127 | 0.1800 | **22.15%** |
| Supervision | 0.016268 | 0.0195 | **16.57%** | `scatter` | 0.025821 | 0.0310 | **16.71%** |
| Overlap | 0.013704 | 0.0179 | **23.44%** | `scatter` | 0.017598 | 0.0230 | **23.49%** |
| Flicker | 0.028917 | 0.0365 | **20.78%** | `scatter` | 0.070581 | 0.0860 | **17.93%** |
| Tail | 0.128198 | 0.1670 | **23.23%** | `scatter` | 0.165471 | 0.2140 | **22.68%** |

Oracle per-case safety extrema across all 128 cases: `det(J) in [0.9367, 1.0718]` (bounds `[0.55, 1.55]`), `max |area_ratio - 1| = 0.04493` (bound `<= 0.10`), `max single-frame overlap = 0.02970` (bound `<= 0.065`).

### Multi-Seed Robustness Sweep (5 Independent 128-Case Draws)

| Seed Pair | Checks | Worst-Regime Headroom Range (5 axes) | Pooled Headroom Range (5 axes) |
|---|---:|---:|---:|
| **Frozen (`90825118 / 651780022`)** | **146/146** | **16.71% – 23.49%** | **16.57% – 23.44%** |
| `111 / 222` | 146/146 | 21.14% – 29.05% | 16.69% – 24.55% |
| `424242 / 77` | 146/146 | 18.45% – 26.66% | 18.56% – 24.06% |
| `9001 / 31337` | 146/146 | 19.53% – 30.88% | 18.40% – 25.06% |
| `5551234 / 888999` | 146/146 | 20.72% – 26.74% | 14.63% – 22.06% |

---

## 5. Hygiene & Artifacts

- Frozen verifier hashes: `authoring/bme-139-miccai-distilling-temporal-coheren/b-round3-freeze.sha256` (verified 6/6 `OK`).
- Controls & sweep logs: `authoring/bme-139-miccai-distilling-temporal-coheren/b-controls/{run3.sh,seedsweep3.sh,r3/*,r3-sweep/*}`.
- Native Harbor jobs: `synth/b-verify-jobs/bme-139-miccai-distilling-temporal-coheren-{oracle,nop}`.
- Temporary verification Docker image `bmebench-b-bme-139-miccai-distilling-temporal-coheren:verify` removed (`docker rmi -f`).
