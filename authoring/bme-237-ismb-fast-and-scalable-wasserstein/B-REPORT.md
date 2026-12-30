# Role B Independent Blind Grader Report — `bme-237-ismb-fast-and-scalable-wasserstein` (Round 1)

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & Real-BME-Systems Authenticity

- **Strict blind design**: Designed and froze the complete hidden verifier (`tests/generator.py`, `tests/grader.py`, `tests/test.sh`, `tests/pristine/**`) purely from the public task files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/panel/**`, `environment/run.py`, `environment/smoke.py`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or any Role A private files.
- **Public handoff & Day-1 anonymity**: All 12 public file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte. Recursive scan confirmed zero publication/author/venue/DOI/arXiv/GitHub leaks and zero local usernames, hostnames, internal paths, or mirror URLs. `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default root user and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems authenticity**: Grounded directly in the upstream 1-Lipschitz neural optimal transport codebase (`LBNN`, `CayleyLayer`, `GroupSort`, `Geometry.field`, `Geometry.transport`). The agent must perform online causal recovery of irreversible single-cell transport distances across 5 pulse–wash–rechallenge intervals per plate under pooled dose mixtures, unpaired 1D Gaussian-blurred detectors, acquisition carryover residue, and pairwise population barcode bleed, while preserving neural transport geometry and exact physical constraints.
- **Contract consistency**: No ambiguity, contradiction, or undocumented tie-break found in `environment/CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- **Harbor 0.28.0 main-container execution**: `tests/test.sh` (`chmod +x`) runs inside the `main` container after agent exit, sets 2-thread CPU caps, creates `/logs/verifier`, cleans up temporary staging via `trap cleanup EXIT`, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **Fresh isolated staging**: `tests/grader.py` verifies SHA-256 hashes of all immutable workspace files (`run.py`, `panel/__init__.py`, `panel/geometry.py`, `panel/layers.py`, `panel/models.py`), then stages **only** `/workspace/panel/ot.py` alongside pristine copies from `tests/pristine/` in a fresh temporary directory. Extra workspace files are ignored.
- **12 Mandatory Hidden Families (65 Cases Total)**:
  1. `integrity_and_contract` (5 cases): `upstream_file_integrity`, `geometry_inheritance_and_attributes` (verifies `Transport` subclasses `Geometry`, preserves `field`/`transport`, exact `LBNN` `phi`/`score`/`direction`/`source`), `anti_bypass_lbnn_sensitivity` (verifies non-trivial field magnitude and genuine sensitivity to `LBNN` potential shift), `determinism_and_no_cross_plate_leak` (plate B solo vs after plate A, `max_abs_diff <= 1e-8`), and `stream_protocol_and_finiteness` (exact synchronous binary `<Q`+NPZ wire protocol over 24 plates × 5 epochs, zero trailing stdout bytes, finite float64 `(112,9,40)`).
  2. `physical_constraints_and_safety` (4 cases, `<= 1e-8` scalar tolerance across all `24 × 5 × 112 × 9 × 40` outputs): `bounds_and_nonnegative_markers` (`0 <= s <= 3` and `y = geom.transport(s) >= 0`), `dose_monotonicity`, `time_monotonicity`, and `rank_order_preservation` (`-geom.phi(y)` nondecreasing in untreated rank order).
  3. `resource_and_runtime_budget` (2 cases): `stream_wall_time <= 600.0 s` and `runner_peak_rss <= 3072.0 MiB` (`VmHWM` + `wait4` `ru_maxrss`).
  4. **8 Adversarial Operating Regimes** (3 independent synthetic plates per regime = 1,680 gate-intervals each, interleaved in a fixed pseudorandom plate order so plate index never reveals regime; 6 metrics per regime = 48 cases):
     - `regime_balanced`: loading pulse, near washout, stronger rechallenge, reduced exposure, final pulse; sampling moving from boundary into interval (`fraction` 1.00 → 0.74), `sigma ∈ [0.15, 0.20]`, depth `18.5k–23k`, `carry ≈ 0.14–0.16`, `bleed ∈ [0.04, 0.28]`.
     - `regime_broad_blur`: broader optical blur `sigma ∈ [0.24, 0.29]`.
     - `regime_dose_overlap`: more overlapping 3×5 well dose mixtures (`0.32` uniform blend).
     - `regime_low_depth`: reduced event yield (`10k–13k` counts per histogram).
     - `regime_sensitive_slow`: lower half-response `C ≈ 0.62`, slower relaxation `tau ≈ 0.88`.
     - `regime_resistant_fast`: higher `C ≈ 1.58`, faster relaxation `tau ≈ 0.35`.
     - `regime_steep`: steeper Hill cooperativity `h ≈ 2.05`.
     - `regime_high_residue`: increased acquisition residue `carry ≈ 0.30–0.34`.
  5. `pooled_sla` (6 cases): RMS of the 8 regime errors per metric (`Cell`, `Mean`, `Local`, `Dose`, `Flux`, `Detector`), evaluated with exact unrounded `<=` float64 comparisons against `CONTRACT.md` ceilings.

Each hidden plate uses an independent full-rank `LBNN(48, [48], groups=24)` with diverse `GroupSort(24)` activation regions across cells within each gate, exact unit `||v||_2 = 1`, exact linearity `-phi(x + s v) = q + s` and `x + s v >= 0` on `[0, 3]`, smooth rank profiles in the 0..3-cycle cosine basis `cos(m*pi*r)` (`m = 0..6`, flat endpoint derivatives, decaying high-frequency amplitudes), and verified read/endpoint rank monotonicity.

---

## 3. Discrimination Control Matrix (All 5 Controls Failed `0.0`)

All private control scripts and outputs live in `authoring/bme-237-ismb-fast-and-scalable-wasserstein/b-controls/r1/` (never inside `tasks/`).

| Control | Description | Pass / Total | Failed Families | Stream Wall | Peak RSS | Pool Ratios (`Cell / Mean / Local / Dose / Flux / Det`) | Reward |
|---|---|---:|---:|---:|---:|---|---:|
| `nop` | Untouched starter zero-field `panel/ot.py` | 10 / 65 | 10 / 12 | 12.18 s | 599.6 MiB | `53.63x / 106.48x / 3.16x / 21.14x / 20.31x / 44.98x` | **0.0** |
| `standalone_bypass` | Compilable bypass ignoring `Geometry` & `LBNN` | 1 / 65 | 12 / 12 | 1.34 s | 0.0 MiB | Rejected at inheritance, anti-bypass & runner `issubclass` | **0.0** |
| `decoupled_static` | Full `Geometry` + joint ODE/carry/bleed MLE, constant per-gate params (no rank profiles) | 11 / 65 | 9 / 12 | 313.53 s | 746.7 MiB | `7.05x / 8.36x / 3.16x / 5.88x / 2.94x / 6.08x` | **0.0** |
| `strong_competent_baseline` | Clean, bug-free 2-step classical solver (exact 2×2 de-bleed, sequential de-carry, 3-mode cosine smooth rank + ODE on both detectors, strict physical projection) | 11 / 65 | 9 / 12 | 216.91 s | 716.7 MiB | `1.78x / 1.46x / 1.77x / 1.60x / 1.53x / 1.55x` | **0.0** |
| `r0_winner` | Archived Round 0 winning module (`a-controls/r0_winner/panel/ot.py`) | 7 / 65 | 11 / 12 | 170.29 s | 735.3 MiB | `5.91x / 9.61x / 4.23x / 4.63x / 5.39x / 4.98x` (+ bound/time/rank violations) | **0.0** |

`strong_competent_baseline` passes all 11 integrity, anti-bypass, determinism, physical safety (`0` violations), wall-time, and memory checks, yet decisively fails **every single one of the 54 quantitative SLA checks** across all 8 regimes and Pool (ratios `1.32x–1.94x`), confirming strong discrimination against competent myopic/2-step heuristics.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Oracle Headroom

- **Harbor `oracle`**: `reward = 1.0`, `65 / 65` pass, `0` exceptions, total Harbor verifier elapsed **`81.65 s`** (stream wall `68.04 s`, runner peak RSS `749.4 MiB`). Timeout ratio: `720.0 / 81.65 = 8.82×` (`>= 4×`).
- **Harbor `nop`**: `reward = 0.0`, `10 / 65` pass, `0` exceptions, stream wall `10.43 s`, runner peak RSS `599.8 MiB`.
- **Oracle non-SLA diagnostics**: `upstream_file_integrity = True`, `geometry_inheritance_and_attributes = True`, `anti_bypass_lbnn_sensitivity = True` (`field_rms=0.4767, lbnn_sensitivity_rms=0.25839`), `determinism_and_no_cross_plate_leak = True` (`max_abs_diff=0.000e+00`), bounds/markers/dose/time violations `0.000e+00`, rank-order max violation `7.550e-15 <= 1e-8`.

### Oracle vs Strong-Competent Baseline vs Ceilings (and Oracle Headroom)

| Regime | Cell (Oracle / Base / Ceil / HR) | Mean (Oracle / Base / Ceil / HR) | Local (Oracle / Base / Ceil / HR) | Dose (Oracle / Base / Ceil / HR) | Flux (Oracle / Base / Ceil / HR) | Detector (Oracle / Base / Ceil / HR) |
|---|---|---|---|---|---|---|
| Balanced | 0.01280 / 0.03719 / 0.02001 (**+36.0%**) | 0.00550 / 0.01068 / 0.00753 (**+27.0%**) | 0.00262 / 0.00859 / 0.00450 (**+41.7%**) | 0.00640 / 0.01438 / 0.00927 (**+31.0%**) | 0.01095 / 0.02547 / 0.01657 (**+33.9%**) | 0.00407 / 0.01209 / 0.00736 (**+44.7%**) |
| Broad blur | 0.01577 / 0.03861 / 0.02242 (**+29.7%**) | 0.00668 / 0.01154 / 0.00793 (**+15.7%**) | 0.00349 / 0.00892 / 0.00525 (**+33.6%**) | 0.00782 / 0.01520 / 0.01044 (**+25.1%**) | 0.01288 / 0.02668 / 0.01808 (**+28.7%**) | 0.00385 / 0.00970 / 0.00679 (**+43.3%**) |
| Dose overlap | 0.01552 / 0.04073 / 0.02310 (**+32.8%**) | 0.00645 / 0.01224 / 0.00770 (**+16.2%**) | 0.00307 / 0.00876 / 0.00501 (**+38.8%**) | 0.00782 / 0.01667 / 0.01102 (**+29.1%**) | 0.01284 / 0.02854 / 0.01936 (**+33.7%**) | 0.00400 / 0.01067 / 0.00739 (**+45.8%**) |
| Low depth | 0.01651 / 0.03954 / 0.02447 (**+32.5%**) | 0.00687 / 0.01184 / 0.00863 (**+20.3%**) | 0.00328 / 0.00872 / 0.00533 (**+38.5%**) | 0.00820 / 0.01522 / 0.01107 (**+25.9%**) | 0.01375 / 0.02914 / 0.01993 (**+31.0%**) | 0.00515 / 0.01273 / 0.00832 (**+38.2%**) |
| Sensitive slow | 0.01267 / 0.03585 / 0.02030 (**+37.6%**) | 0.00502 / 0.01114 / 0.00813 (**+38.3%**) | 0.00252 / 0.00793 / 0.00447 (**+43.6%**) | 0.00618 / 0.01465 / 0.00944 (**+34.5%**) | 0.01107 / 0.02523 / 0.01688 (**+34.4%**) | 0.00418 / 0.01201 / 0.00767 (**+45.5%**) |
| Resistant fast | 0.01332 / 0.03784 / 0.02124 (**+37.3%**) | 0.00509 / 0.01070 / 0.00812 (**+37.4%**) | 0.00273 / 0.00842 / 0.00474 (**+42.5%**) | 0.00712 / 0.01637 / 0.01004 (**+29.0%**) | 0.01129 / 0.02673 / 0.01807 (**+37.5%**) | 0.00396 / 0.01127 / 0.00728 (**+45.7%**) |
| Steep | 0.01415 / 0.03945 / 0.02036 (**+30.5%**) | 0.00564 / 0.01179 / 0.00799 (**+29.4%**) | 0.00279 / 0.00851 / 0.00443 (**+37.1%**) | 0.00871 / 0.02040 / 0.01061 (**+17.9%**) | 0.01225 / 0.02870 / 0.01738 (**+29.5%**) | 0.00417 / 0.01163 / 0.00738 (**+43.5%**) |
| High residue | 0.01363 / 0.03988 / 0.02158 (**+36.8%**) | 0.00550 / 0.01179 / 0.00656 (**+16.1%**) | 0.00281 / 0.00880 / 0.00491 (**+42.8%**) | 0.00674 / 0.01547 / 0.00879 (**+23.3%**) | 0.01160 / 0.03043 / 0.01830 (**+36.6%**) | 0.00432 / 0.01293 / 0.00794 (**+45.6%**) |
| **Pool** | 0.01436 / 0.03866 / 0.02173 (**+33.9%**) | 0.00588 / 0.01148 / 0.00784 (**+25.0%**) | 0.00293 / 0.00859 / 0.00484 (**+39.5%**) | 0.00742 / 0.01615 / 0.01012 (**+26.7%**) | 0.01212 / 0.02767 / 0.01810 (**+33.0%**) | 0.00423 / 0.01167 / 0.00753 (**+43.9%**) |

- **Binding minimum oracle headroom across all 54 continuous SLAs**: **`+15.74%`** (`Broad blur / Mean`: `0.00668 / 0.00793`), with the tightest continuous axes landing squarely in the `15%–25%` sweet spot (`Broad blur / Mean` `+15.7%`, `High residue / Mean` `+16.1%`, `Dose overlap / Mean` `+16.2%`, `Steep / Dose` `+17.9%`, `Low depth / Mean` `+20.3%`, `High residue / Dose` `+23.3%`, `Pool / Mean` `+25.0%`).

---

## 5. Verdict

**`ready_for_c`** — Independent blind verifier frozen in `tasks/bme-237-ismb-fast-and-scalable-wasserstein/tests/`, all 5 discrimination controls (`nop`, `standalone_bypass`, `decoupled_static`, `strong_competent_baseline`, and archived `r0_winner`) fail `0.0`, native Harbor 0.28.0 `oracle=1.0` (`81.65 s`, `>= 15.74%` headroom on every SLA, `0` exceptions) and `nop=0.0` (`0` exceptions) verified, and temporary Docker verify image removed.
