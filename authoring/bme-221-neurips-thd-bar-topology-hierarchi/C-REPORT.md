# Role C Independent Engineering, Real-Systems & Anonymity Audit · Round 2 (Post-Repair Approval)

- **Task ID**: `bme-221-neurips-thd-bar-topology-hierarchi`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**

---

## Executive Summary

All four defects from the prior Round 2 Role C rejection have been cleanly resolved and independently verified:
1. Stray `environment/model/__pycache__/*.pyc` bytecode files have been deleted; the entire `tasks/bme-221-neurips-thd-bar-topology-hierarchi/` tree now has **0** bytecode/cache files and **0** anonymity, provenance, or internal-path leaks.
2. `tests/generator.py` has been properly calibrated using an independent blind Bayesian reference solver (`ref_blind_bayes`, `46/46`, `reward=1.0`, `+19.34%` to `+37.50%` headroom) with genuinely near-zero `oob_low` monitor energy (`0.34–0.50 µV` Frobenius norm vs `~220 µV` normal OOB).
3. Fresh native Harbor 0.28.0 double-baseline runs post-dating all edits confirm **`oracle = 1.0` (`46/46`, `0` exceptions, `80.32s`, `593,240 KiB` peak RSS, `+20.96%` to `+37.46%` headroom)** and **`nop = 0.0` (`8/46`, `0` exceptions, `4.00s`)**.
4. `B-REPORT.md` and `B-STATUS.json` have been updated for Round 2 and match all control and Harbor receipts exactly, with `6/6` wrong controls failing `0.0` (including `ctrl4_strong_competent` across all 4 regimes + Pooled, `ctrl5_archived_r1_winner`, and `ctrl6_archived_r0_winner`).

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| `seed_spec.json` `pub_year` | `2025` (NeurIPS 2025, *"THD-BAR: Topology Hierarchical Derived Brain Autoregressive Modeling for EEG Generic Representations"*) | PASS |
| `paper.pdf` validity | Valid `PDF document, version 1.5` (`%PDF-1.5`, 25 pages) via symlink to prefetched source | PASS |
| `paper.txt` full text | `85,804` bytes (`>= 14,000` chars required) | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `a7d86eb307b7f8f1df1884a31910b27e68effdfb` (exact match to `seed_spec.json`) | PASS |
| `PROVENANCE.md` mapping | Maps concrete Paper Sections/Equations/Algorithms (§2.1, §2.2 Eqs. 1–2, Fig. 3, Algs. 1–2, §2.2 Eq. 3, §2.3 Eqs. 4–5, App. D/G/H) to upstream files (`model/standard_1020_chorder.py`, `model/norm_ms_quantizer.py`) with SHA-256 fingerprints | PASS |
| Substantive upstream integration | `environment/model/standard_1020_chorder.py` (verbatim 90-channel 10-20 5-scale hierarchy `1/3/12/36/90` = 142 nodes) and `environment/model/norm_ms_quantizer.py` (`Phi`, `NormMSVectorQuantizer`, `group_chans_by_mean`, `expand_chans_by_copy`, `decode`, `regional`) are on the critical execution path (`ctrl2_standalone_bypass = 0.0`, failing `input_response_twice_book2` and all 25 SLAs) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

| Check | Result | Status |
|---|---|---|
| Full-tree scan of `tasks/bme-221-neurips-thd-bar-topology-hierarchi/` (all 15 files) | `grep -rnEi` across paper title, authors, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 matches** | PASS |
| Stray bytecode / cache / archive check | `find` for `*.pyc`, `__pycache__`, `.DS_Store` returned **0 files** (15 clean source/config files total) | PASS |
| `PUBLIC-HANDOFF.md` 8-file SHA-256 integrity | All 8 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/model/__init__.py`, `environment/model/norm_ms_quantizer.py`, `environment/model/standard_1020_chorder.py`) match `PUBLIC-HANDOFF.md` byte-for-byte | PASS |
| `task.toml` metadata & schema | `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0` | PASS |

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Multiresolution 90-channel 10-20 scalp EEG dequantization (`1/3/12/36/90` tree) with `Phi` center-tap channelwise residual refinement, 200 Hz 1-second packets, fixed external reference, microvolt calibration, and coupled causal online Bayesian inference over hierarchical source tokens, switching pickup states, drifting/resetting 3-monitor electrode contact couplings, paired interleaved amplifier-lane circular buffer shift and range faults `(2 floor(i/3) + (i mod 3) - 1) mod 30`, heavy-tailed `95 µV` contact impulses, and zone/full telemetry bursts.
- **Dockerfile & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), sets `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically on CPU with peak RSS `593,240 KiB` (~`0.57 GiB <= 3 GiB`).
- **Oracle Integrity**: `solution/solve.sh` strictly appends `solution/encoder.inc` after `# Editable streaming encoder` in `/workspace/model/norm_ms_quantizer.py`; grep audit confirmed zero `/tests/` references, file I/O, networking, or cheating.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **No Algorithm-Recipe Leak**: `instruction.md` and `environment/CONTRACT.md` specify the generative signal/sensor model, interface, physical bounds, and scoring metrics cleanly without leaking closed-form inference recipes.
- **Fair Headroom (`>= 15%`)**:
  - Native Harbor `oracle`: min headroom **`+20.96%`** (`combined_W`), max headroom **`+37.46%`** (`drift_F`) across all 25 continuous SLAs.
  - Independent Blind Bayesian Reference (`ref_blind_bayes`, executed at `18:18:57` after final `tests/generator.py` edit at `17:31:39`): **`46/46` (`reward=1.0`)**, min headroom **`+19.34%`** (`impulses_L`), max headroom **`+37.50%`** (`drift_F`).
- **Strong Control Discrimination (`6/6` wrong controls fail `0.0`, all executed after final `tests/generator.py` edit)**:
  - `ctrl1_nop`: `0.0` (`8/46`)
  - `ctrl2_standalone_bypass`: `0.0` (`20/46`, fails `F03` input-response + 25/25 SLAs)
  - `ctrl3_decoupled_static`: `0.0` (`21/46`, fails 25/25 SLAs)
  - `ctrl4_strong_competent`: `0.0` (`28/46`, passes `F01–F04, F10` and `W`, fails **18/25 SLAs across all 4 regimes + Pooled**: `L, I, F` in every regime plus `A` in Reseating, Combined, and Pooled)
  - `ctrl5_archived_r1_winner`: `0.0` (`21/46`, fails 25/25 SLAs across all 4 regimes + Pooled)
  - `ctrl6_archived_r0_winner`: `0.0` (`21/46`, fails 25/25 SLAs across all 4 regimes + Pooled)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (both post-date all task/test edits and share identical `task_checksum = 04e2f2cd2e2b34feee3c91195f0f40903cf95b21f339799f5b369c350bccbc20`):

| Job | Trial Dir | Finished (CST) | `exception_info` | `reward.txt` | Passed / Total | Elapsed | Peak RSS | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bme-221-neurips-thd-bar-topology-hierarchi-oracle` | `bme-221-neurips-thd-bar-topology__yimNywS` | `18:20:50` | `null` | **`1.0`** | **`46 / 46`** | `80.32s` | `593,240 KiB` (`0.57 GiB`) | **PASS** |
| `bme-221-neurips-thd-bar-topology-hierarchi-nop` | `bme-221-neurips-thd-bar-topology__XjttwHx` | `18:21:25` | `null` | **`0.0`** | **`8 / 46`** | `4.00s` | `581,804 KiB` (`0.55 GiB`) | **PASS** |

---

## 6. Direct Ground-Truth & Contract Spot-Check (PASS)

Executed read-only verification in `bmebench-base-neuro-signal:arm64` (`python3 -B`) checking hidden verifier math directly against `environment/CONTRACT.md`:
1. **Fixed prefix integrity**: Prefix up to `    # Editable streaming encoder\n` is `4768` bytes with SHA-256 `1b1b2edb4758f6fa8c5f1265f8592b446ac41a311a5db7dea5062a5b8283a838`, matching `tests/verify.py` exactly.
2. **Decoder & regional exactness**: `max |NormMSVectorQuantizer.decode - geometry.decode_fixed| = 8.88e-16` and `max |NormMSVectorQuantizer.regional - geometry.regional_fixed| = 2.22e-16`.
3. **Circular shift & lane geometry**: `np.roll(x, b)` matches `X[i, (j - b) mod 200]` identically for all `b in [-3..3]`; `CH_LANE` produces exactly 30 anchor leads `(0, 1)` and 30 paired two-channel lanes per `(2 floor(i/3) + (i mod 3) - 1) mod 30`.
4. **Bank orthogonality & `oob_low` monitor energy**: `max |bank @ bank.T - 100 I| = 7.52e-14`; `oob_low` blocks have genuinely near-zero out-of-band Frobenius norm (`0.34–0.50 µV << 1 µV`, vs `~220 µV` normal OOB).
5. **Scoring & causal IPC**: Confirmed `tests/geometry.py` implements `W`, `L` (scale-2 contrast on `(b,a)` changes including startup), `A`, `I`/`F` (argmax usual token split on nodes `4..141`), and 625-path absent-zone / `M=0` conditional squared-loss expectation; `tests/worker.py` enforces strict packet-by-packet pipe delivery, writable snapshots, caller mutation isolation, and silent stdout.

---

## Final Decision

Zero defects remain across paper/repo grounding, anonymity, real-BME-systems authenticity, mathematical contract fidelity, control discrimination, and native Harbor 0.28.0 verification. Approved **`ready_for_luna`** with score **96 / 100**.
