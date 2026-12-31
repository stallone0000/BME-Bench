# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-287-neurips-deft-disentanglement-enhan` (Round 1)

**Verdict**: **`ready_for_luna`**  
**Audit Score**: **98 / 100**  
**Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Grounding (PASS)

- **Seed & Paper Verification**:
  - `authoring/bme-287-neurips-deft-disentanglement-enhan/seed_spec.json`: `pub_year = 2026` (`NeurIPS`), title *"DEFT: Disentanglement-Enhanced Fine-Tuning for EEG Foundation Models"*, `arXiv:2610.14497v1`.
  - `paper.txt` exists via prefetch link: **116,509 bytes** (`>= 14,000` chars), confirmed matching full text of `arXiv:2610.14497v1`.
  - `paper.pdf` exists via prefetch link: **3,847,732 bytes**, valid `PDF document, version 1.7` (`%PDF-1.7`).
  - `PROVENANCE.md` explicitly maps Paper Sections 2, 3.1–3.4, 4.1–4.4, Appendices B, C, D.1 (Eqs. 1–26), and F.4 to concrete files and line ranges in `CBraMod/disentangle_v7/model.py` (`149–288`, `289–366`, `414–432`, `746–792`, `932–1001`), `data.py`, `train.py`, and `preprocessing/preprocessing_bciciv2a_gdf.py`, and clearly documents the Round 1 synthetic acquisition extensions.
- **Official Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` resolves to the read-only prefetch checkout with exact `git rev-parse HEAD = 875b95fe729c07b8b20b69c1104651863f984682` (matching `seed_spec.json` and `PROVENANCE.md`).
  - `CBraMod/disentangle_v7/model.py` (59,077 bytes) and `CBraMod/LICENSE` (1,068 bytes, MIT) exist in `upstream-repo/`.
  - `environment/model.py` directly embeds the upstream `GaussianInferenceLayer` (including `_predict`, harmonic-mean precision fusion, sequential `torch.logsumexp` log-space gating) and 4-layer `GaussianBranchDisentangler` (`layer1_static -> layer2_dynamic -> layer3_static -> layer4_dynamic`) on the critical scored execution path.
  - Role B verified `ctrl2_standalone_bypass == 0.0` (17/43): tampering with the frozen prefix above `# BEGIN EDITABLE` immediately fails `frozen_prefix_byte_match` and scoring is executed through `tests/frozen_ref.py` in an isolated process.

---

## 2. Day-1 Anonymity, Hygiene & Container Compliance (PASS)

- **Zero Provenance & Host-Identity Leaks**:
  - Case-insensitive recursive regex scan across `tasks/bme-287-neurips-deft-disentanglement-enhan/` for paper title, author surnames/full names, `DEFT`, `CBraMod`, `wythedee`, `NeurIPS`, `arXiv`/`bioRxiv`, `2610.14497`, `github.com`/`gitlab.com`, `doi.org`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
  - `environment/LICENSE` matches `upstream-repo/CBraMod/LICENSE` byte-for-byte; its MIT copyright holder (`Jiquan Wang`) is not a paper author.
  - Zero dotfiles or symlinks exist inside `tasks/bme-287-neurips-deft-disentanglement-enhan/`.
- **Public Handoff Integrity**:
  - All 7 agent-visible files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/model.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) match `PUBLIC-HANDOFF.md` SHA-256 hashes byte-for-byte.
- **Container & `task.toml` Hygiene**:
  - `task.toml`: `author_name = "BME-Bench"`, `category = "T01_BSP"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]`.
  - `environment/Dockerfile`: uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), copies only the 4 public workspace files, runs 100% offline deterministically on CPU, and stays well within the `<= 3072 MiB` combined peak RSS budget (`1551.7 MiB` measured).

---

## 3. Real-BME-Systems Authenticity Audit (PASS)

- Genuine biomedical signal processing & wearable EEG inverse problem grounded in the upstream EEG disentanglement adapter:
  - 4×4 scalp electrode grid at 200 Hz (16 non-overlapping 1 s windows, 8–12 Hz mu and 18–22 Hz beta bands, cortical motor fields + frontal ocular + temporal muscle lead fields with signed lobes).
  - Physical cap/acquisition effects: orthogonal Sylvester-Hadamard 5-coloring contact-telemetry pilot `P` at 31/37/43/49 Hz (2.25 µV RMS), nonstationary disjoint adjacent conductive bridging `L` with trial-specific change point, unknown per-electrode gains `g` with drift + bridge jump + common step, shared 4-epoch band-response shifts `f_b`, common reference pickup `q`, single-electrode bursts `U`, Gaussian amplifier noise `E`, and clustered/persistent replacement faults erasing `P`.
  - Coupled directly to the frozen upstream 4-layer `GaussianBranchDisentangler.decode(grid, prior, logp)` returning `(Ĉ, Ŝ)` evaluated on suppression, resting profile, temporal change, lateralization, clean reconstruction, and quiet-coordinate false excursions.
- Not an offline JSONL puzzle, not a generic `model.fit()` wrapper, and not a self-certifiable convex KKT or self-fuzzable exact-output problem.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No Algorithm Leakage in `CONTRACT.md`**:
  - `environment/CONTRACT.md` specifies only the forward physical model, exact pilot definition, latent coordinate relation, I/O contract, frozen `decode` path, resource budgets, and acceptance formulas/ceilings — zero hints or closed-form inference recipes.
- **100% Fairness & Oracle Headroom**:
  - Every tested requirement, unit/index convention, hard bound (`|Ĉ|<=4, |Ŝ|<=2, |Ẑ|<=4`), timing/RSS budget, and all 30 RMS ceilings in `tests/grader.py` match `environment/CONTRACT.md` verbatim.
  - Across all 30 continuous RMS ceilings in the Harbor oracle run, oracle headroom ranges from **+21.06%** (`motion_suppression`, `0.083356 <= 0.1056`) to **+61.38%** (`rapid_subject`, `0.013980 <= 0.0362`), with binding axes cleanly in the fair sweet spot (`motion_suppression` +21.06%, `overlap_suppression` +23.94%, `motion_lateralization` +24.23%, `motion_quiet` +24.88%).
  - Zero flaky host-load microbenchmarks: oracle 12-cohort prepare takes `13.20 s` against a `240.0 s` budget (`max_call = 2.29 s` vs `70.0 s`), replay takes `1.35 s` vs `70.0 s`, and full verification takes `76.94 s` vs `600.0 s` (7.80× safety factor).
- **Non-Trivial Discrimination Controls (`authoring/.../b-controls/logs/`)**:
  - All 6 controls independently verified from saved `results.json` / `reward.txt` receipts:
    - `ctrl1_nop`: `reward = 0.0` (18/43, fails all 5 scoring families)
    - `ctrl2_standalone_bypass`: `reward = 0.0` (17/43, fails `integrity_and_antibypass` + all 5 scoring families)
    - `ctrl3_decoupled_static`: `reward = 0.0` (13/43, fails all 5 scoring families)
    - `ctrl4_strong_competent`: `reward = 0.0` (21/43, fails all 5 scoring families despite pilot demod + fault screening + CP bridging + LOO burst removal + GLS + debiasing)
    - `ctrl4b_smoothed_competent`: `reward = 0.0` (29/43, fails 4 scoring families — `wet`, `motion`, `overlap`, `pooled` — even with temporal log-gain smoothing and 4-epoch DP `f_b` segmentation)
    - `ctrl5_r0_winner`: `reward = 0.0` (13/43, archived Round 0 `gpt-6.2-sol medium` winning strategy fails all 5 scoring families)
- **Clean Oracle Solution**:
  - `solution/solve.sh` and `solution/estimator.py` contain zero references to `/tests`, zero network/external data, and cleanly integrate below `# BEGIN EDITABLE`.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-287-neurips-deft-disentanglement-enhan-oracle/bme-287-neurips-deft-disentangle__fwMepSz`)**:
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward = 1.0`, timestamps `2026-12-31T10:57:31Z` -> `10:59:09Z`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: **43 / 43** passed across all 9 hidden families (`integrity_and_antibypass` 6/6, `determinism_and_statelessness` 1/1, `resource_and_latency_budget` 5/5, `physical_hard_bounds` 1/1, `regime_wet` 6/6, `regime_motion` 6/6, `regime_overlap` 6/6, `regime_rapid` 6/6, `pooled_multi_regime_sla` 6/6); `fresh_worker_replay_cohort11` `max_abs_diff = 0.000e+00 <= 1e-5`; `combined_peak_rss = 1551.7 MiB <= 3072.0 MiB`; `submission_silence = 0 bytes`; `workspace_immutability = True`.
- **Nop (`bme-287-neurips-deft-disentanglement-enhan-nop/bme-287-neurips-deft-disentangle__EFcSzJs`)**:
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward = 0.0`, timestamps `2026-12-31T10:59:19Z` -> `11:00:44Z`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: **18 / 43** passed (all 5 scoring families failed 1/6 each).

---

## 6. Direct Ground-Truth Spot-Checks Against `CONTRACT.md` (PASS)

1. **Frozen Prefix & Isolated Decode**: `tests/frozen_ref.py[:11656]` matches `environment/model.py` up through `    # BEGIN EDITABLE\n` byte-for-byte (`SHA-256 = 1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1`), and `grader.py:_decode_frozen` runs a fresh `frozen_ref.GaussianBranchDisentangler(6, num_transition_components=2, remove_gate_init=6).eval().decode(...)` inside the verifier process.
2. **Hadamard 5-Coloring Pilot Physics**: Independently verified `H` (8×8 Sylvester-Hadamard) and `P[e, j]` formula in `tests/hidden_phantom.py` against `CONTRACT.md`: exact per-electrode RMS `2.25 µV` (`< 1e-12` error), orthogonal to 8–12 Hz and 18–22 Hz source bands, and `(r + 2c) mod 5` guarantees zero collisions across all 24 adjacent electrode pairs on the 4×4 grid.
3. **Metric Definitions, Float64 Promotion & Ceilings**: Verified AST-extracted `CEILINGS` in `tests/grader.py` match all 30 values in `CONTRACT.md` identically; verified `_cohort_error_stats` promotes `(c_hat, s_hat, c_true, s_true)` to `float64` before checking `|Ĉ|<=4, |Ŝ|<=2, |Ẑ|<=4` and computing `suppression` (`ct < -0.35`), `change` (`w=1..15`), `lateralization` (`d in {0,3}`, `w=3..13` inclusive via `3:14`), `reconstruction`, and `quiet` (`|ct| < 0.05` on `w=3..13`).
4. **Resource & Isolation Enforcement**: Verified `tests/isolated_worker.py` scrubs `/tests` from `sys.path`, enforces read-only C-contiguous `float32` inputs, captures OS fd-1 stdout bytes, and checks exact shapes, dtypes, finiteness, and inclusive ranges `[-5,5]`, `[-2,2]`, `[-7,7]` matching `CONTRACT.md`.

---

## 7. Score Breakdown

| Dimension | Score | Notes |
|---|---:|---|
| Paper & Upstream Repo Grounding | 20 / 20 | 2026 NeurIPS full text + valid PDF, exact commit SHA, verbatim upstream adapter on critical path |
| Anonymity & Hygiene | 20 / 20 | Zero provenance/host/mirror leaks, verbatim non-author MIT license, clean Dockerfile & `task.toml` |
| Real-BME-Systems Authenticity | 20 / 20 | Authentic wearable EEG inverse problem with physical contact telemetry, bridging, interference & faults |
| Anti-Shortcut, Fairness & Discrimination | 19 / 20 | Zero recipe leakage, `+21.06%` min headroom, 6 controls fail `0.0` (incl. 2 strong baselines + R0 winner) |
| Harbor 0.28.0 Receipts & Verifier Soundness | 19 / 20 | Verified `oracle=1.0` (43/43) & `nop=0.0` (18/43), `0.0` replay diff, 7.8× timeout & 2× RSS headroom |
| **Total** | **98 / 100** | **Approved: `ready_for_luna`** |
