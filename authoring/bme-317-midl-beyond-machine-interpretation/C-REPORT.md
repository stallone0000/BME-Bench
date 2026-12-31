# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-317-midl-beyond-machine-interpretation`

**Final Decision:** `ready_for_luna`  
**Audit Score:** `96 / 100`  
**Defects:** `0`

---

## 1. Strict 2025–2026 Paper & Official Repository Grounding

- **Paper metadata (`seed_spec.json`, `PROVENANCE.md`):** `pub_year = 2026` (MIDL 2026, PMLR 315:36–55).
- **Full-text artifacts on disk:**
  - `authoring/bme-317-midl-beyond-machine-interpretation/paper.pdf`: verified valid PDF 1.7 (`1.5 MiB`, 20 pages).
  - `authoring/bme-317-midl-beyond-machine-interpretation/paper.txt`: verified `46,061` bytes (`>= 14,000` threshold).
  - `authoring/bme-317-midl-beyond-machine-interpretation/PROVENANCE.md`: maps concrete paper sections, figures, and equations (Fig. 1, §3 Eq. 1–4, Fig. 2, §4.1–4.2, §5.1–5.2, Appendices A–F) to exact upstream repo files and line numbers.
- **Official repository (`upstream-repo/`):**
  - Verified `git rev-parse HEAD` == `0ae51b205c974bcbd388e3127c2dcd6cc43e46c2`, matching `seed_spec.json` and `PROVENANCE.md` exactly.
- **Substantive critical-path integration:**
  - `environment/ecg_data.py` embeds the exact upstream `_hpf`, `_notch`, and `preprocess_ecg_250hz` from `upstream-repo/NegCLIP/ecg_data_detail.py` (lines 55–93), executed for every recording by fixed `stream.py`.
  - `environment/ecg_loss.py` embeds the exact upstream bidirectional multi-positive + explicit owner hard-negative softplus objective (`paired_loss`) from `upstream-repo/NegCLIP/ecg_loss_detail.py` (lines 47–67), executed for every site and statement field inside fixed `reader.py`.
  - Role B's `ctrl2_bypass` confirms modifying `reader.py` to bypass `paired_loss` fails immediately (`reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible files scanned:** `instruction.md`, `task.toml`, and all files under `environment/` (`CONTRACT.md`, `Dockerfile`, `LICENSE`, `ecg_data.py`, `ecg_loss.py`, `reader.py`, `smoke.py`, `stream.py`).
- **Paper/author/venue/URL leak scan:** `0` matches for paper title, author surnames (`Kwak`, `Liu`, `Nizam`, `Richter`, `Uriel`, `Okin`, `Sabuncu`), venue (`MIDL`, `PMLR`, `315`, `2026`), institutions (`Cornell`, `Weill`), repo/method identifiers (`tyoung`, `overread`, `NegCLIP`), DOIs, arXiv/bioRxiv IDs, or URLs.
- **Local infrastructure leak scan across entire `tasks/bme-317-midl-beyond-machine-interpretation/` tree:** `0` matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance:** `version = "1.0"`, `author_name = "BME-Bench"`, `category = "T01_BSP"`, `difficulty = "hard"`, no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Environment Hygiene

- **Domain authenticity (`T01_BSP`, `neuro-signal`):** Genuine 12-lead surface ECG restoration and vectorcardiographic representation engineering grounded in Einthoven's law and Goldberger's augmented limb-lead geometry, sparse limb-channel gain miscalibration, baseline wander/TP step shifts, 50/60 Hz + harmonic line pickup, non-stationary EMG bursts, impulsive electrode pops, and contact dropouts, coupled with the upstream paired machine/expert over-read transfer loss (`paired_loss` + `reader.py`). Not a toy JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Docker & runtime hygiene:**
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, and pins 2-thread BLAS/OMP/Torch env vars.
  - Runs 100% offline and deterministically on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`), peak RSS `913.87 MiB <= 3072 MiB` (`3 GiB`).
- **Oracle solution integrity:** `solution/solve.sh`, `solution/physical.py`, and `solution/embedding.py` contain clean physical DSP/geometry and waveform descriptors, preserve frozen prefixes byte-for-byte, and never access `/tests/`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No recipe leak / non-triviality:** `CONTRACT.md` defines the exact interface, physical invariants, coordinate conventions, and grading formulas without leaking any closed-form restoration or encoding algorithm.
- **100% Fairness & Headroom:** Every tested invariant, slice index, phenotype convention, and SLA threshold is explicitly stated in `CONTRACT.md`. Oracle achieves `+18.2%` to `+23.8%` headroom across all 5 pooled and all 5 worst-site continuous metrics (all `>= 15%`), with zero flaky host-load microbenchmarks and `15.1x` verifier timeout margin (`600s / 39.698s`).
- **Role B discrimination controls (verified from `b-controls/`):**
  - `ctrl1_nop`: `0.0` (`6/8` checks)
  - `ctrl2_bypass`: `0.0` (`5/7` checks, immediate `integrity_reader.py` failure)
  - `ctrl3_naive`: `0.0` (`22/39` checks, fails all 6 regimes and all 5 pooled axes)
  - `ctrl4_strong_baseline`: `0.0` (`25/39` checks, fails all 6 regimes and 3 pooled axes)
  - `ctrl5_strong_with_gain_calib`: audited source directly — genuinely competent classical ECG pipeline (zero-run linear interp, Hampel despiker, 50/60/100/120 Hz notches + 48 Hz LPF, edge detrend, 4-of-6 consensus limb-gain calibration, active-lead Einthoven/Goldberger projection, hexaxial angle + early/late precordial + QRS duration features) — still scores `0.0` (`28/39` checks, failing 5/6 regimes, 2 pooled axes, and 3 worst-site axes).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

- **Oracle (`bme-317-midl-beyond-machine-interpretation-oracle` / `bme-317-midl-beyond-machine-inte__mFuuWZV`):**
  - `verifier/reward.txt`: `1.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `39/39` checks passed across all 9 families (`elapsed_sec: 39.698`, `worker_peak_mib: 913.87`, `max_limb_identity_err: 0.0`, `determinism_and_site_isolation: 0.0 diff`, `no_global_handoff_restore_to_encode: 0.0 diff`).
  - Timestamps (`2026-12-31 19:51:54`) strictly post-date the latest edit to all task files (`19:47:09`).
- **NOP (`bme-317-midl-beyond-machine-interpretation-nop` / `bme-317-midl-beyond-machine-inte__nxm2FU2`):**
  - `verifier/reward.txt`: `0.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `6/8` checks passed (integrity & RSS pass; `stream_main_execution` fails cleanly on `NotImplementedError`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Frozen prefixes & SHA-256 integrity (`b_grade.py` vs `environment/`):** Independently recomputed SHA-256 digests of `reader.py` (`452f86...`), `stream.py` (`163d3c...`), `ecg_data.py[:1390]` (`ab9cc4...`, immediately before `def restore(`), and `ecg_loss.py[:1040]` (`63ee14...`, immediately before `def encode(`). All four match `b_grade.py` byte-for-byte, and `has_hook_marker` (`raw[prefix_len - 1:]`) plus AST checks accurately permit helper imports before the top-level hook while blocking protected symbol redefinition/rebinding.
2. **Coordinate conventions & Einthoven/Goldberger identities (`b_phantom.py` & `b_grade.py` vs `CONTRACT.md`):** Verified `_limb_from_xy` sets `I = vx`, `II = 0.5*vx + (sqrt(3)/2)*vy`, so `aVF = II - 0.5*I = sqrt(0.75)*vy` and `atan2(aVF / sqrt(0.75), I) = atan2(vy, vx) = theta`, matching `CONTRACT.md`'s orthogonal frontal axis convention and `[-30°, +90°]` inclusive ordinary bounds exactly. Verified `check_physical_invariants` checks all 4 limb identities to `<= 1e-5 mV` and bounds `[-5, 5]` mV / `[-10, 10]` across all support and query beats.
3. **Metric slices, pooled averages & boundary probe (`b_grade.py` & `b_phantom.py` vs `CONTRACT.md`):** Verified query-only scoring (`N_SUPPORT = 54`, `N_QUERY = 90`), exact slices `42:81` (QRS `42..80`), `0..41 ∪ 81..155` (surrounding), `43:81 - 42:80` (slope `k = 42..79`), unweighted 12-site pooled mean, exact inclusive thresholds (`0.066/0.082`, `0.112/0.123`, `0.098/0.113`, `0.810/0.793`, `0.807/0.794`), and boundary probe compliance (`marks[0] = 90`, `marks[9] = 2380`, `>= 4/6` limb & all `V1–V6` unit gain, remaining `1–2` limb gains in `[0.5, 2.0]`).

---

## Verdict

All hard-reject gates pass with zero defects (`score = 96`). Approved as **`ready_for_luna`**.
