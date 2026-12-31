# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-283-ieeetnsre-deep-learning-based-esti`

## Verdict: `ready_for_luna` (Score: **96 / 100**)

Zero real defects found across full-text paper/repo grounding, anonymity/hygiene, real-BME-systems authenticity, anti-shortcut/fairness verification, ground-truth spot-checks, and native Harbor 0.28.0 receipts.

---

## 1. Strict 2025–2026 Paper + Official Repo Verification

| Check | Result | Evidence |
|---|---|---|
| Publication Year (`2025–2026`) | **PASS** | `seed_spec.json`: `pub_year = 2026`, `IEEE TNSRE` (DOI `10.1109/tnsre.2026.3697513`, arXiv `2608.02408`). |
| Full-Text Paper (`paper.pdf` & `paper.txt`) | **PASS** | `paper.pdf` is a valid PDF 1.7 (13 pages, 2,566,572 bytes, matching title/authors); `paper.txt` is 70,506 bytes (`>= 14,000` chars). |
| `PROVENANCE.md` Traceability | **PASS** | Maps paper sections/tables/figures (II.A–F, III.B–E, IV.A–C, V, Tables II–VI, Figs. 1–5) to 11 verified files in `upstream-repo/`. |
| Official Upstream Repo Checkout & SHA | **PASS** | `git -C upstream-repo rev-parse HEAD` == `f509b8dd289d847be1a7e51220c03209ff4c0c3c` (exact match to `seed_spec.json` and `PROVENANCE.md`). |
| Substantive Critical-Path Integration | **PASS** | `environment/encoder.py` matches `upstream-repo/models/cnn_bilstm.py` **byte-for-byte** (`diff -u` empty, 2,476 bytes). `frames.py` quaternion operators match `scripts/external_validation/06_export_virtual_imu.py` and `gait.py` standardization/windowing/overlap reconstruction matches `scripts/external_validation/15_infer_gait_cycles.py`. Verifier enforces SHA-256 immutability, prefix integrity, anti-monkeypatch handle identity, frozen `state_dict` checksum, and `>= 576` `CNN_BiLSTM.forward` calls (`standalone-bypass == 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

| Scope | Result | Verification |
|---|---|---|
| Agent-visible files (`instruction.md`, `task.toml`, `environment/*`; no task-root `README.md`) | **PASS** | Zero matches for paper title, author names, venue (`TNSRE`), DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, or disease label (`Parkinson`). |
| Binary weights (`environment/source.npy`) | **PASS** | Verified raw NPY v1.0 header: `{'descr': '<f4', 'fortran_order': False, 'shape': (15496,)}` (61,984 data bytes, flat little-endian float32, no pickle/object metadata). |
| Local / Infra / Mirror Hygiene (entire `tasks/bme-283-ieeetnsre-deep-learning-based-esti/`) | **PASS** | Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). |
| `task.toml` Compliance | **PASS** | `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`. (`solution/THIRD_PARTY_NOTICE` stays outside agent-visible container workspace.) |

---

## 3. Real-BME-Systems Authenticity Gate

- **Domain Authenticity**: **PASS**. Executes an authentic 3-IMU wearable gait bilateral vGRF estimation pipeline — sensor-to-world quaternion transformation (`frames.world`), multi-device clock-warp & biased-beacon synchronization (`frames.synchronize`), overlapping 64-tick standardization and inference through the frozen upstream `CNN_BiLSTM` regressor (`encoder.py` + `source.npy`), and participant-calibrated multi-segment inertial total-force & direction-specific bilateral weight-transfer reconstruction (`gait.reconstruct`). Neither a stdin/stdout JSONL puzzle nor a generic black-box `model.fit()` wrapper.
- **Container & Resource Compliance**: **PASS**. `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets thread caps (`=2`), runs 100% offline deterministically, and stays well within the `<= 3 GiB` budget (`596.68 MiB` peak RSS).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut & Recipe Secrecy**: **PASS**. Not self-fuzzable or self-certifiable; `CONTRACT.md` specifies coordinates, physical envelope, interfaces, invariants, and grading formulas/thresholds without leaking closed-form algorithm recipes. `solution/solve.sh` + `install.py` + `repair.py` touch only the two legal function regions, never access `/tests/`, and contain no hardcoded seeds or simulator basis functions.
- **Ground-Truth Spot-Checks (`tests/verify_bme283.py` & `tests/sim_gait.py` vs `environment/CONTRACT.md`)**:
  1. **Out-of-range clock endpoints (`verify_bme283.py` L318–328)**: Uses `force_endpoint_sign=(-9.0, 9.0)` and asserts `t_oo[0,0] < -2.0` and `t_oo[-1,1] > N + 1.0`. Directly derivable from `CONTRACT.md` ("First and last acquisition times need not coincide with the back endpoints... Negative times and times past N−1 are legal"), with ~7 ticks of margin against false failure.
  2. **Physical envelope parity (`sim_gait.py` L245–425)**: Verified stride frequency (`0.76–1.18 Hz`), stance duty (`[0.59, 0.72]`), phase asymmetry (`<= 0.22 rad`), combined vGRF bounds (`[0.55, 1.55] BW`, nonnegative), axis gains (`[0.72, 1.32]`), registration delays (`[-0.8, 2.2]` ticks), resonances (`7.5–35 Hz`, `zeta 0.42–0.88`), clock warp (`|T - i| <= 18`, `diff(T) in [0.85, 1.15]`), beacon spacing/bursts (`1–3` bursts, `1–5 s`, `2–15` ticks, final beacon within 60 rows of end), spikes (up to 52 events, 1–3 rows, up to 9× scale), and packet gaps (up to 7 bursts of 6–25 rows + endpoint gaps up to 12 rows) all strictly honor `CONTRACT.md`.
  3. **Grading formulas, weighting & limits (`verify_bme283.py` L42–60, L119–144, L412–432)**: All five error metrics (`clock`, `bilateral`, `total`, `transfer` on `min(Y_L, Y_R) >= 0.04`, `loading_rate`), equal-weight 12-regime pooling (`10×20 + 2×44 = 288` walks), pooled/per-regime limits, antipodal tolerance (`1e-10`), and repeat determinism (`1e-12`) match `CONTRACT.md` verbatim.
- **Wrong-Control Discrimination**: **PASS**. Independently verified `b-controls/results/r1/*/results.json`:
  - `ctrl1_nop`: `reward = 0.0` (`5/7` passed; fails `modified_frames.py`, `modified_gait.py`).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`6/7` passed; fails `immutable_pipeline.py`).
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`24/41` passed; fails all 12 regimes + pooled).
  - `ctrl4_strong_competent_baseline` (genuinely competent Tukey-biweight IRLS beacon spline + Butterworth multi-lag Ridge with physical projection): `reward = 0.0` (`32/41` passed; fails 5 regimes `R02/R03/R04/R06/R12` + 4 of 5 pooled metrics: clock `0.8767`, bilateral `1.7778`, total `2.4755`, transfer `4.0130`).
  - `solvability_check` (Round 0 winning strategy — cross-sensor sync + decomposed S/share multi-lag Ridge): `reward = 0.0` (`28/41` passed; fails 10 regimes + 3 of 5 pooled metrics: clock `0.4174`, bilateral `1.7167`, loading_rate `0.5875`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Directly audited `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-283-ieeetnsre-deep-learning-based-esti-{oracle,nop}` (both completed *after* the final edit timestamps of all files in `tasks/bme-283-ieeetnsre-deep-learning-based-esti/`):

- **Oracle (`bme-283-ieeetnsre-deep-learning__7XnESCh`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `46.7 s` total wall time (`09:58:55Z`–`09:59:42Z`).
  - `verifier/results.json`: `41/41` checks passed (`0` failed), `seed_base: 739151`, `walk_runtime_sec: 27.203` (`19.5×` under `530 s` walk budget / `22.1×` under `600 s` verifier timeout), `peak_rss_mib: 596.68`, `cnn_bilstm_forward_calls: 576`.
  - **Independently recomputed oracle headroom**:
    - Pooled: clock `19.90%`, bilateral `18.50%`, total `19.95%`, transfer `17.12%`, loading_rate `18.64%`.
    - Worst regime: clock `21.64%`, bilateral `18.89%`, total `24.28%`, transfer `21.75%`, loading_rate `21.28%`.
    - All 10 continuous metrics sit in **`17.12%–24.28%`** headroom (`>= 15%`).
- **Nop (`bme-283-ieeetnsre-deep-learning__UosBMbm`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `16.7 s` total wall time.
  - `verifier/results.json`: `5/7` checks passed, `2` failed (`modified_frames.py`, `modified_gait.py`).

---

## 6. Score Breakdown

- Paper & Upstream Repo Grounding: **25 / 25**
- Anonymity, Hygiene & Packaging: **15 / 15**
- Real-BME-Systems Authenticity & Resource Profile: **20 / 20**
- Contract Fairness, Headroom & Ground-Truth Parity: **18 / 20** (minor observation: `sim_gait.py` is clean and contract-compliant; slight synthetic coupling simplification vs real human gait is properly disclosed as engineering phantom in `CONTRACT.md` and `PROVENANCE.md`)
- Anti-Bypass & Control Discrimination: **18 / 20**
- **Total**: **96 / 100** → **APPROVED (`ready_for_luna`)**.
