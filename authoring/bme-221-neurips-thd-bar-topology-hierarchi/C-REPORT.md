# Role C Independent Engineering, Real-Systems & Anonymity Audit · Round 2

- **Task ID**: `bme-221-neurips-thd-bar-topology-hierarchi`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Verdict**: **`needs_b_repair`**
- **Audit Score**: **42 / 100**

---

## Executive Summary

Role A's Round 2 task definition, paper/repository grounding, real-BME-systems authenticity, `CONTRACT.md` specification, and text-file anonymity are solid. However, **Role B's Round 2 verification failed four hard gates**:

1. **Native Harbor 0.28.0 `oracle` FAILED (`reward.txt = 0.0`, 24/46 passed, 22/25 continuous SLAs failed)** on Role B's newly written Round 2 `tests/` suite.
2. **Uncalibrated / Information-Theoretically Impossible `tests/generator.py`**: Role B wrote a Round 2 generator without calibrating `SUITE_CFG` against an independent blind Bayesian reference solver (`ref_blind_bayes` was never run in `b-controls/r2_results/`). Direct mathematical verification shows that even an **omniscient genie** given exact `(g, b, a, u)`, zero impulses, and exact parent tokens gets leaf innovation Brier loss `I = 0.2966–0.3595` (already exceeding the `0.2600–0.3210` ceilings). In addition, `oob_rms` during `oob_low` (`0.12–0.50 µV`, Frobenius norm `4.05–11.28 µV`) is neither genuinely near-zero out-of-band energy nor resolvable above `1.5 µV` white noise + `95 µV` impulses.
3. **Stale Round 1 `B-REPORT.md` and `B-STATUS.json`**: Both files are still from Round 1 (`2026-12-31 15:01:19`), predating Round 2 Role A (`15:29:23`), Round 2 `tests/` (`16:33:51`), `b-controls/r2_results/` (`16:36–16:53`), and Round 2 Harbor jobs (`16:54–16:57`). They falsely report `"status": "ready_for_c"`, `"harbor_oracle_reward": 1.0`, `52` cases, `96` recordings, `30` SLAs (including `O`), and deleted Round 1 verifier filenames (`ref_model.py`, `workloads.py`, `run_verifier.py`).
4. **Anonymity / Internal-Path Leak via Stray `environment/model/__pycache__/*.pyc`**: Two bytecode files (`__init__.cpython-312.pyc` and `standard_1020_chorder.cpython-312.pyc`, created at `2026-12-31 15:30:39` after Role A froze `r2/frozen.sha256` at `15:26:27`) sit inside `tasks/bme-221-neurips-thd-bar-topology-hierarchi/environment/model/__pycache__/`, embed literal host paths containing `/data/shared`, `neurips`, and `thd-bar`, and are copied into the agent container via `COPY model/ model/` in `environment/Dockerfile`.

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| `seed_spec.json` `pub_year` | `2025` (NeurIPS 2025, *"THD-BAR: Topology Hierarchical Derived Brain Autoregressive Modeling for EEG Generic Representations"*) | PASS |
| `paper.pdf` validity | Valid `PDF document, version 1.5` (`%PDF-1.5`, 25 pages) via symlink to prefetched source | PASS |
| `paper.txt` full text | `85,804` bytes (`>= 14,000` chars required) | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `a7d86eb307b7f8f1df1884a31910b27e68effdfb` (exact match to `seed_spec.json`) | PASS |
| `PROVENANCE.md` mapping | Concrete section/equation/algorithm-to-file table (§2.1, §2.2 Eqs. 1–2, Fig. 3, Algs. 1–2, §2.2 Eq. 3, §2.3 Eqs. 4–5, App. D/G/H -> `model/standard_1020_chorder.py`, `model/norm_ms_quantizer.py`) + SHA-256 fingerprints | PASS |
| Substantive upstream integration | `environment/model/standard_1020_chorder.py` (verbatim 90-channel 10-20 5-scale hierarchy) and `environment/model/norm_ms_quantizer.py` (`Phi`, `NormMSVectorQuantizer`, `group_chans_by_mean`, `expand_chans_by_copy`, `decode`, `regional`) verified AST-identical against upstream; on critical execution path (`standalone_bypass = 0.0`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (FAIL — Role B `__pycache__` Leak)

| Check | Result | Status |
|---|---|---|
| Text files in `tasks/bme-221-neurips-thd-bar-topology-hierarchi/` (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/model/*.py`, `solution/*`, `tests/*`) | `grep -rniI` across paper title/authors/venue/DOI/arXiv/GitHub/usernames/hostnames/groups/`/data/shared`/domestic mirrors returned **0 matches** | PASS |
| `PUBLIC-HANDOFF.md` 8-file SHA-256 integrity | All 8 public files match `PUBLIC-HANDOFF.md` byte-for-byte | PASS |
| `task.toml` metadata & schema | `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0` | PASS |
| Binary files in `tasks/bme-221-neurips-thd-bar-topology-hierarchi/` | **FAIL**: `environment/model/__pycache__/__init__.cpython-312.pyc` and `environment/model/__pycache__/standard_1020_chorder.cpython-312.pyc` (mtime `2026-12-31 15:30:39`, created after Role A finished at `15:29:23`) embed literal strings `/data/shared/benchmarks/bme-bench/tasks/bme-221-neurips-thd-bar-topology-hierarchi/environment/model/...` (leaking `/data/shared`, `neurips`, and `thd-bar`), which `COPY model/ model/` in `Dockerfile` copies into the agent container | **FAIL** |

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic BME Computation**: Multiresolution 90-channel 10-20 scalp EEG dequantization (`1/3/12/36/90` = 142 tree nodes) with `Phi` center-tap channelwise refinement, 200 Hz 1-second packets, fixed external reference, microvolt calibration, coupled causal online Bayesian inference across discrete tree tokens, switching pickup states, drifting/resetting 3-monitor electrode contact couplings, paired interleaved ADC circular-buffer offset & range faults (`(2 floor(i/3) + (i mod 3) - 1) mod 30`), heavy-tailed `95 µV` contact impulses, and full-zone outages.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), sets `PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, peak RSS `594,348 KiB` (~`0.57 GiB <= 3 GiB`) in Harbor oracle run.
- **Oracle Integrity**: `solution/solve.sh` only appends `encoder.inc` after `# Editable streaming encoder` in `/workspace/model/norm_ms_quantizer.py`; does not inspect `/tests/` or cheat.

---

## 4. Native Harbor 0.28.0 Receipts Audit (HARD FAIL)

Inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Job | Trial Dir | `exception_info` | `verifier/reward.txt` | Passed / Total | Elapsed | Peak RSS | Status |
|---|---|---|---:|---:|---:|---:|---|
| `bme-221-neurips-thd-bar-topology-hierarchi-oracle` | `bme-221-neurips-thd-bar-topology__wzJqA6E` (finished `16:56:34`) | `null` | **`0.0`** | **24 / 46** (22 FAILED) | `116.40s` | `594,348 KiB` | **HARD FAIL** |
| `bme-221-neurips-thd-bar-topology-hierarchi-nop` | `bme-221-neurips-thd-bar-topology__xi9x2CL` (finished `16:57:03`) | `null` | `0.0` | `8 / 46` | ~`7s` | `< 3 GiB` | PASS |

### Oracle Continuous Metric Failures on Role B's Uncalibrated Round 2 `tests/`

All 17 static, determinism, mutation-isolation, permutation-equivariance, input-response, boundary-probe, and resource checks passed (`100%` of `F01–F04`, `F10`, plus all 4 `*_20_recordings_valid` physical-bound checks), proving the oracle implementation satisfies the interface and physical contract. **22 of 25 continuous SLA checks failed**:

| Regime | W (ceil) | L (ceil) | A (ceil) | I (ceil) | F (ceil) |
|---|---:|---:|---:|---:|---:|
| **Drift** | **4.3459** (4.2969) FAIL | **2.8063** (1.1317) FAIL | 2.6236 (2.6356) PASS | **0.4221** (0.2862) FAIL | **0.2302** (0.0821) FAIL |
| **Reseating** | 4.2713 (4.3293) PASS | **2.5206** (1.1133) FAIL | 2.5386 (2.6362) PASS | **0.3910** (0.2894) FAIL | **0.1986** (0.0741) FAIL |
| **Impulses** | **4.8950** (4.4405) FAIL | **2.1317** (0.9451) FAIL | **2.8282** (2.5461) FAIL | **0.3451** (0.2600) FAIL | **0.1781** (0.0671) FAIL |
| **Combined** | **6.5712** (5.4012) FAIL | **3.9317** (1.3316) FAIL | **3.8447** (3.1447) FAIL | **0.5082** (0.3210) FAIL | **0.3178** (0.0919) FAIL |
| **Pooled** | **5.0209** (4.5325) FAIL | **2.8476** (1.1097) FAIL | **2.9588** (2.6905) FAIL | **0.4166** (0.2839) FAIL | **0.2312** (0.0773) FAIL |

---

## 5. Ground-Truth Spot-Check & Root-Cause Analysis

### A. Contract Formula Spot-Check (`tests/geometry.py`, `tests/verify.py`, `tests/worker.py`) — PASS
Spot-checked 5 critical hidden assertions directly against `environment/CONTRACT.md`:
1. **Lane assignment** (`geometry.py` L106–112): `(2 * (i // 3) + (i % 3) - 1) % 30` for `i % 3 != 0`, fixed `(0, 1)` for `i % 3 == 0`. Exact match.
2. **Local contrast `L`** (`geometry.py` L267–271, `generator.py` L215–231): subtracts scale-2 group mean (`regional_fixed(E)`, including missing channels) from `E = D - C`, evaluates `||R||^2 / 2` over received channels whose actual `(b, a)` changed from the previous packet (including changes from `(0, 1)` at `t=0`). Exact match.
3. **Absent-zone & `M=0` conditional squared-loss expectation** (`geometry.py` L234–265): averages squared `W` and `A` losses over all 625 paths below the true current root (`M > 0`), or additionally over `global_p[prev_root]` (`M == 0`). Exact match.
4. **Innovation/Conforming Brier split `I`/`F`** (`geometry.py` L273–285): includes local nodes `4..141` with `>= 1` received electrode; uses `argmax` (first maximizer) of `local_p[n - 4, true_parent]`. Exact match.
5. **Physical bounds & IPC causality** (`geometry.py` L163–199, `worker.py`): enforces `P >= 0`, `P <= 1 + 1e-9`, `|sum(P,1)-1| <= 1e-7`, `A in [0, 100]`, Jensen lower bound `||D|| - 1e-6`, triangle upper bound `+ 1e-6`, and strict packet-by-packet pipe delivery. Exact match.

### B. Root Cause of Oracle Failure in `tests/generator.py` — FAIL
1. **Mathematically Impossible SNR in `SUITE_CFG`**: Running a direct genie Bayes-optimal lower bound on Role B's `tests/generator.py` (giving the solver exact ground-truth `g, b, a, u`, zero impulses, and exact parent tokens at scales 0–3) yields leaf-node innovation Brier loss:
   - `Drift`: `I_leaf = 0.3278` (ceiling `0.2862`), `F_leaf = 0.0646` (ceiling `0.0821`)
   - `Reseating`: `I_leaf = 0.3251` (ceiling `0.2894`), `F_leaf = 0.0668` (ceiling `0.0741`)
   - `Impulses`: `I_leaf = 0.2966` (ceiling `0.2600`), `F_leaf = 0.0537` (ceiling `0.0671`)
   - `Combined`: `I_leaf = 0.3595` (ceiling `0.3210`), `F_leaf = 0.0644` (ceiling `0.0919`)
   Role B never calibrated `SUITE_CFG` (`book_scale=11.4, scale_mults=[1.24, 1.14, 0.54, 0.30, 0.26], sigma_lo=1.08, sigma_hi=1.72, usual_lo=0.60, usual_hi=0.72`) with an independent blind Bayesian reference solver (`ref_blind_bayes` is missing from `b-controls/r2_results/`).
2. **Miscalibrated Low-OOB Monitor Energy**: `tests/generator.py` L240 sets `oob_rms = rng.uniform(0.12, 0.50)` during `oob_low` blocks, yielding Frobenius norm `4.05–11.28 µV` (median `8.1 µV`). This violates the spirit of `CONTRACT.md` ("periods with very little energy outside the bank") while still being too weak relative to `1.5 µV` white noise + `95 µV` impulses for OOB lag cross-correlation.
3. **Missing Round 2 `B-REPORT.md` & `B-STATUS.json`**: Both files remain stale from Round 1 (`15:01:19`).

---

## Mandatory Action Items for Role B (`needs_b_repair`)

1. **Delete stray bytecode leak**: Remove `tasks/bme-221-neurips-thd-bar-topology-hierarchi/environment/model/__pycache__/` and never import `environment/model` on the host without `PYTHONDONTWRITEBYTECODE=1` (`python3 -B`).
2. **Calibrate Round 2 `tests/generator.py` via an independent blind Bayesian reference solver**:
   - Set `oob_low` blocks to genuinely near-zero out-of-band RMS (e.g., `~0.005–0.035 µV`, Frobenius norm `<< 1 µV`).
   - Calibrate `SUITE_CFG` (`book_scale`, `scale_mults`, `sigma_lo/hi`, `usual_lo/hi`, `field_scale`, dropout counts) so an independent Round 2 blind Bayesian reference solver AND native Harbor `oracle` both pass **46/46** checks with **`>= 15%` headroom** on all 25 ceilings, while all wrong controls (`nop`, `standalone_bypass`, `decoupled_static`, `strong_competent`, `archived_r1_winner`, `archived_r0_winner`) fail `0.0` (with `strong_competent` failing across `>= 3` regimes and `archived_r1_winner` failing `0.0`).
3. **Re-run native Harbor 0.28.0 `oracle` and `nop`**: Verify `oracle` achieves `reward.txt == 1.0`, `46/46`, `exception_info == null`, and `nop` achieves `reward.txt == 0.0`, `exception_info == null`.
4. **Update `B-REPORT.md` and `B-STATUS.json` for Round 2**: Document the Round 2 hidden verifier (`generator.py`, `geometry.py`, `verify.py`, `worker.py`, `test.sh`), Round 2 control matrix (including `archived_r1_winner = 0.0` and `strong_competent = 0.0` across `>= 3` regimes), independent blind reference calibration, and fresh Harbor `oracle=1.0` / `nop=0.0` receipts.
