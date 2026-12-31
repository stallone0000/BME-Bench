# Role C Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-224-ieeejbhi-singlem-single-channel-la`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (GPU, `linux/arm64`)
- **Decision**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year | `seed_spec.json`: `pub_year = 2026` (`IEEE JBHI`, DOI `10.1109/jbhi.2026.3732223`) | PASS |
| Full-text paper on disk | `paper.pdf` resolves to a valid 903 KB PDF 1.7 document (`%PDF-1.7`); `paper.txt` is `86,150` bytes (`>= 14,000` chars) | PASS |
| Provenance mapping | `PROVENANCE.md` maps Sections III.A–G, IV.A–E, V.A–D, VI.A–C directly to pinned upstream files (`SingLEM/model.py`, `SingLEM/checkpoints/singlem_downstream_excluded.pt`, `preprocessing/extract_features/adapters/singlem.py`, `preprocessing/build_trials/profiles/{profiles,transforms}.py`, `experiments/run_experiment.py`), all confirmed present in `upstream-repo/` | PASS |
| Exact upstream commit SHA | `git -C upstream-repo rev-parse HEAD` == `6db5b5af95f12b6180ffa762723a71ef06c92a4b` (matches `seed_spec.json` and `PROVENANCE.md`) | PASS |
| Substantive source integration on critical path | `diff` of lines 1–322 between `upstream-repo/SingLEM/model.py` and `environment/model.py` shows only a 1-line docstring anonymization (`"""SingLEM for EEG representation learning"""` -> `"""Frozen EEG representation learning"""`); `environment/weights.bin` (`13,086,916` bytes = `3,271,729` `<f4` floats) carries the exact frozen encoder weights; `environment/adapter.py` adapts the upstream 128-sample/96-stride extractor; `runner.py` hooks `adapter.model`, `adapter.model.cnn`, `adapter.model.TransformerEncoder`, and `EEGEncoder.receive`; Role B proved `02_standalone_bypass == 0.0` (`19/66`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-visible files scanned** (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/docker-compose.yaml`, `environment/model.py`, `environment/adapter.py`, `environment/smoke.py`, `environment/LICENSE`, `environment/weights.bin`) plus `solution/**` and `tests/**`:
  - Zero paper title (`SingLEM`, `Single-Channel Large EEG Model`), author names (`Sukhbaatar`, `Imamura`, `Inoue`, `Murakami`, `Hassan`, `Han`, `Chanpornpakdi`, `Tanaka`), venue (`IEEE`, `JBHI`), DOI (`10.1109/jbhi.2026.3732223`), arXiv/bioRxiv ID (`2509.17920`), or GitHub/GitLab URLs.
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `strings` scan of `environment/weights.bin` confirms pure raw float32 weights with zero embedded archive/PyTorch/metadata strings.
  - `environment/LICENSE` retains only the required MIT copyright notice (`Copyright (c) 2025 TTLAB at TUAT`) with no paper/author/URL leak.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 1`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic BME computation**: Single-channel 128 Hz scalp EEG representation-preserving telemetry coupling:
  - 4th-order zero-phase Butterworth `0.5–50 Hz` physiological conditioning with readout noise across 6 realistic clinical/physiological EEG regimes (occipital alpha & sensorimotor mu/beta ERD/ERS, N2 sleep spindles/K-complexes & N3 slow waves, cross-frequency PAC & broadband fast activity, ERPs & epileptiform spike-waves, state switches & ocular blinks, EMG muscle bursts & RC contact pop/decay artifacts);
  - Unlabeled intermittent piecewise-constant digital acquisition offsets (`±16, ±32, ±48 µV`, 0–6 disjoint runs of 1–24 samples separated by `>= 28` guard samples) that must be disambiguated from genuine physiological transients;
  - Strict 164-slot orthonormal DCT-II `int16` sparse wire format (`|y| <= 100 µV`);
  - Differentiable two-grid neural inference through the frozen 12-layer CNN+Transformer EEG encoder across 375 ms staggered receiver grids (`o=0`, `o=48`) under a `2B..448B` CUDA forward-view budget.
- **Container & resource hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` (verified present locally), keeps default `root` user, pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` for deterministic offline execution.
  - `environment/docker-compose.yaml` reserves 1 NVIDIA GPU via standard BME-Bench template without elevated capabilities.
  - Measured Harbor oracle peak RSS `2304.4 MiB <= 3072 MiB (3 GiB)` and peak CUDA reserved `840.0 MiB <= 2048 MiB (2 GiB)`.

---

## 4. Anti-Shortcut, Fairness & Contract Alignment (PASS)

- **No recipe leakage**: `CONTRACT.md` specifies only the observation model, receiver/transmitter interfaces, hook/view accounting, wire decoder, distortion metrics, and per-regime limits. It leaks none of the oracle solution's algorithmic mechanisms (55 Hz FIR stop-band matched-filter offset estimation, 128-row neural Jacobian + rank-one OBS downdate support selection, or batched BFGS nonlinear refinement).
- **Clean oracle solution**: `solution/solve.sh` only strips `raise NotImplementedError` from `model.py` / `adapter.py` and appends `solution/views` and `solution/codec`; zero access to `/tests/`.
- **Fair oracle headroom**: Across all 42 continuous SLAs (pooled + 6×6 regimes), minimum oracle headroom is **`+15.69%`** (`regime_5_muscle_contact_L`, `0.1029 <= 0.1220`), with pooled headrooms `+18.14%` (`L`) to `+33.31%` (`W`). Total verification runtime is `94.862 s` vs `600.0 s` timeout (`6.32x` headroom; candidate subprocess `91.445 s` vs `480.0 s` = `5.25x`).
- **Wrong-control discrimination (`10/10` failed `reward = 0.0` on final frozen `tests/`)**:
  - Verified timestamps on all 10 control result folders in `authoring/.../b-controls/r1/results/` (`17:00:56`–`17:09:21 +0800`, after final `tests/workload.py` at `16:57:37 +0800`):
    - `01_nop`: `0.0` (`6/7`)
    - `02_standalone_bypass`: `0.0` (`19/66`, fails hooks + all 7 quality families)
    - `03_decoupled_static_lp95`: `0.0` (`24/66`, fails all 7 quality families)
    - `04_r0_archived_winner_exact`: `0.0` (`19/66`, fails budget + all 7 quality families)
    - `05_r0_archived_winner_budget_trimmed`: `0.0` (`24/66`, fails all 7 quality families — proves Round-0 winner fails in Round 1)
    - `06_strong_competent_offset_lp95_adam`: `0.0` (`31/66`, fails all 7 quality families — competent greedy offset detector + LP95 + 90-step CUDA Adam)
    - `07_strong_gn_naive_median_fault`: `0.0` (`24/66`, fails all 7 quality families)
    - `08_stopband_lp95_bfgs`: `0.0` (`64/66`, fails `regime_2_fast`)
    - `09_stopband_r0_obs_no_LT`: `0.0` (`59/66`, fails `L` across all 7 scopes)
    - `10_stopband_lp95_gn`: `0.0` (`65/66`, fails `regime_2_fast` `W`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

- **Oracle receipt** (`synth/b-verify-jobs/bme-224-ieeejbhi-singlem-single-channel-la-oracle/bme-224-ieeejbhi-singlem-single__ub94vEg`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: c6e360855f2bb0128ba5af7451d7b7cc25c92196c68837fcb910112ca74b0abe`, started `2026-12-31T08:57:45Z` (after last task file edit at `08:57:37Z` = `16:57:37 +0800`).
  - `verifier/results.json`: `66/66` passed across all 11 families (`static_integrity_and_contract`, `execution_accounting_and_resources`, `receiver_probe_and_autograd`, `interface_wire_and_boundary`, `quality_pooled_384`, and `regime_0_rhythms`..`regime_5_muscle_contact`); `probe_forward_match` max_abs `0.000e+00`, `probe_vjp_match` max_abs `1.863e-09`, `permutation_invariance_b4` rel_diff `0.0` across all 6 metrics, `views_per_row = 414.0 <= 448`.
- **Nop receipt** (`synth/b-verify-jobs/bme-224-ieeejbhi-singlem-single-channel-la-nop/bme-224-ieeejbhi-singlem-single__hdAt6wf`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, identical `task_checksum`.
  - `verifier/results.json`: `6/7` passed (`candidate_subprocess_completed` failed with `NotImplementedError`).

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Receiver grid alignment, scaling, and VJP tolerance** (`tests/grade.py:169-174, 437-460`):
   - `_RefEncoder.receive` multiplies by float32 `0.01`, slices `96*j : 96*j+128` (client 0) and `48+96*j : 48+96*j+128` (client 1) for `j=0..3`, and matches `EEGEncoder` `state_dict` parameter ordering bit-for-bit (`probe_forward_match` max_abs `0.000e+00`).
   - Probe includes row 6 with an active `+48 µV` 12-sample digital offset (`workload.py:394-396`) to verify `receive` performs zero acquisition correction, matching `CONTRACT.md`. Tolerance `2e-5 + 1e-4 * |ref|` matches `CONTRACT.md` verbatim.
2. **Spectral (`H`, `L`) and local morphology (`T`) formulas** (`tests/grade.py:199-216`):
   - `fe = np.fft.rfft(e, norm="ortho", axis=-1)`; `H` sums bins `48:182` (`k=48..181`, i.e., `13.24–49.93 Hz`, exact bins inside `13–50 Hz` inclusive); `L` sums `|F[0]|^2 + 2 sum(|F[1:48]|^2)`; `T` computes max 32-sample sliding window energy over all `433` starts `i=0..432` scaled by `464/32 / D`. Exact 1:1 match with `CONTRACT.md`.
3. **Immutable prefix hashes & per-regime SLA table** (`tests/grade.py:25-35`, `tests/workload.py:21-29`):
   - Independently recomputed SHA-256 of immutable prefixes `model.py[:12357]` (`...def receive(self, x):\n`), `adapter.py[:2737]` (`...def pack(self, x):\n`), and full files `LICENSE`, `CONTRACT.md`, `smoke.py`, `weights.bin`: all 6 match `grade.py` byte-for-byte.
   - All 42 threshold values in `workload.LIMITS` match the `CONTRACT.md` table identically.
   - `_verify_faults` enforces all `CONTRACT.md` fault-model invariants (0–6 runs, length 1–24, amplitudes `±16, ±32, ±48 µV`, `>= 28` clean guard samples between runs and at both ends, `|u| <= 100 µV`, `D > 0`).
