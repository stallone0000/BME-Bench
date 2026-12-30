# Role B Blind Independent Verifier Report — `bme-168-miccai-tfusoperator-operator-learn` (Round 2)

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
Before designing or writing any hidden verifier code, only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected. `solution/` and Role A's private artifacts were strictly unread until after `tests/test.sh` and `tests/verify.py` were written and frozen.

- **Day-1 Anonymity & Zero Provenance Leaks**: Confirmed zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 10 frozen supplied files match the exact SHA-256 digests published in `PUBLIC-HANDOFF.md`.
- **Docker Base & User**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user (required by Harbor Codex), and sets single-thread CPU environment variables.
- **Real-BME-Systems Authenticity**: Verified authentic transcranial focused ultrasound (tFUS) systems task extending the upstream frozen 3D neural field operator (`DualEncoder`, `ConditioningModule`, `LatentProcessor`, `Decoder`, `FieldModel` with trained weights in `bank.f32`) for ROI registration, multi-band phaseless array commissioning under impulsive/trigger-slip/baseline-drift corruption, closed-loop viscoelastic pad mechanics with abrupt shocks, 3-substep conservative thermal diffusion feedback driving electronic servo trims, lagging partial-transition hydrophone scans, and phase-wrapped optical bridge interferometry with per-epoch unknown phase reference.
- **Contract Clarity**: `CONTRACT.md` is complete, unambiguous, and free of contradictions or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` + `tests/verify.py`)
- **Harbor 0.28.0 Main-Container Execution**: No separate `tests/Dockerfile`. `test.sh` creates `/logs/verifier`, isolates `/tests` (`chmod 700 /tests`), runs `verify.py` on 1 numerical thread with `trap cleanup EXIT`, handles candidate crashes/timeouts gracefully, and always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 42/42 hidden checks pass, else `0.0`).
- **Root-Process Candidate Isolation**: `verify.py` loads the frozen reference `FieldModel` + `bank.f32` strictly from verified immutable prefixes copied into a private root-only temp directory — candidate code never executes as root. Candidate code executes exclusively inside a `uid=65534, gid=65534` (`nobody:nogroup`) single-thread CPU worker speaking `run.py`'s binary protocol over stdin/stdout pipes with zero Landlock/seccomp interference on `/proc/self/maps`.
- **Strict Causal Online Streaming**: Each of the 304 independent phantom sessions (76 per regime, interleaved across `Oblique`, `Shadow`, `Memory`, `Dropout`) synthesizes and dispatches epoch `e` (`1..8`) only after the worker's response for epoch `e-1` has been received, validated, and committed.
- **8 Adversarial Verification Families (42 Mandatory Hidden Cases)**:
  1. `integrity_and_antibypass` (4 checks): Exact SHA-256 of all 10 frozen files, exact `# Extension point\n` prefix + `<= 4 MB` regular-file check on `models/encoder.py`, `models/model.py`, `models/decoder.py`, world-readable/traversable permissions & zero external symlinks, and anti-bypass verification against fresh reference `bank.f32` forward pass.
  2. `operator_and_physical_invariants` (5 checks): `frames` max error `<= 2e-6`, `carriers` max complex error `<= 3e-6`, `compound` synthesis consistency `<= 5e-6`, finite outputs + `|mean(D)| <= 1e-7` + `D in [-7,7]` + `A in [-1.5,0.95]` + `P in [0,2]` MPa with positive peaks, and thermal diffusion energy conservation (`<= 1e-10`).
  3. `regime_oblique` (6 checks): 76 sessions with 24°–38° tilted helmet & oblique skull slabs.
  4. `regime_shadow` (6 checks): 76 sessions with 4 dense cortical-bone shadowed sectors (`ct ~ 0.74–0.94`) and delayed pad motion (`fraction` lagging behind settled endpoint).
  5. `regime_memory` (6 checks): 76 sessions with persistent mechanics (`rho ~ 0.84–0.92`, `beta ~ 0.80–0.90`), high hydrophone lag (`0.64–0.76`), and high thermal retention (`0.85–0.93`).
  6. `regime_dropout` (6 checks): 76 sessions with split opposing sub-apertures and dropped elements across monitor/drive/commissioning excitations.
  7. `pooled_sla` (6 checks): Arithmetic mean of the 4 regime means across all 304 sessions against the 6 pooled ceilings.
  8. `causality_replay_and_resources` (3 checks): Reverse-order 2-session replay in a fresh `uid=65534` worker verifying byte-for-byte identical `(D, A, P)`, single-process clean exit (`rc_main=0, rc_replay=0, spawned_children=False`), and resource/deadline compliance (`<= 3072 MiB` RSS, `<= 540 s`).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via native `harbor run -e docker`:
- **Oracle (`bme-168-miccai-tfusoperator-operator-learn-oracle`)**: `reward.txt = 1.0`, **42/42 PASS**, **0 Harbor exceptions**, verifier runtime **`53.50 s`** (`verifier.timeout_sec = 600.0` is **11.2×** oracle verify time, exceeding `>= 4×`), peak RSS **`578.7 MiB`** (`<= 3072 MiB`), reverse replay byte-for-byte exact, `max_frame_err = 1.19e-7`, `max_carrier_err = 4.77e-7`, `max_compound_err = 6.38e-8`.
- **Nop (`bme-168-miccai-tfusoperator-operator-learn-nop`)**: `reward.txt = 0.0`, **3/4 PASS (1 FAIL)**, **0 Harbor exceptions**, fails cleanly in `1.72 s` on `NotImplementedError` in `DualEncoder.frames`.
- **Independent Second Oracle (`independent_b_ref_full`)**: Role B's own solver written independently from `CONTRACT.md` also passes **42/42 (`reward = 1.0`)** in `146.0 s` (`Pooled Commission = 0.006456 [+18.44%]`, `Pooled Tracking = 0.012943 [+22.04%]`).

### Oracle Headroom Table Across All 30 Continuous SLAs (304 Sessions)
| Regime | Commission (Limit / Headroom) | Tracking (Limit / Headroom) | Peak (Limit / Headroom) | Field (Limit / Headroom) | Half-max (Limit / Headroom) | Thermal (Limit / Headroom) |
|---|---:|---:|---:|---:|---:|---:|
| **Oblique** | 0.006352 (0.007782 / **+18.38%**) | 0.013159 (0.018226 / **+27.80%**) | 0.005896 (0.009918 / **+40.55%**) | 0.007377 (0.010825 / **+31.85%**) | 0.005883 (0.011991 / **+50.94%**) | 0.003101 (0.005765 / **+46.22%**) |
| **Shadow** | 0.006839 (0.008778 / **+22.09%**) | 0.013444 (0.017520 / **+23.27%**) | 0.005812 (0.008921 / **+34.85%**) | 0.007322 (0.010041 / **+27.08%**) | 0.005573 (0.010986 / **+49.27%**) | 0.002971 (0.005446 / **+45.45%**) |
| **Memory** | 0.006012 (0.007559 / **+20.47%**) | 0.012922 (0.015396 / **+16.07%**) | 0.005732 (0.008079 / **+29.05%**) | 0.007165 (0.009183 / **+21.97%**) | 0.005481 (0.009957 / **+44.95%**) | 0.002740 (0.005104 / **+46.32%**) |
| **Dropout** | 0.006556 (0.008058 / **+18.64%**) | 0.012468 (0.016275 / **+23.39%**) | 0.005587 (0.009217 / **+39.38%**) | 0.005838 (0.009403 / **+37.91%**) | 0.004624 (0.009349 / **+50.54%**) | 0.002826 (0.005531 / **+48.90%**) |
| **Pooled** | 0.006440 (0.007916 / **+18.65%**) | 0.012998 (0.016601 / **+21.70%**) | 0.005757 (0.008898 / **+35.30%**) | 0.006926 (0.009715 / **+28.71%**) | 0.005390 (0.010412 / **+48.23%**) | 0.002909 (0.005362 / **+45.74%**) |

Every single one of the 30 continuous SLAs has **`>= 16.07%`** oracle headroom (Pooled binding axes: **+18.65%** Commission, **+21.70%** Tracking — squarely in the `15%–24%` sweet spot).

---

## 4. Mandatory Discrimination Control Matrix (8 Independent Wrong Controls + 2 Oracles)
All controls (kept privately in `authoring/bme-168-miccai-tfusoperator-operator-learn/b-controls/r2/`) were evaluated end-to-end through `/tests/test.sh` inside Docker (`--cpus=2`, single-threaded worker):

| Control | Description | Reward | Pass/Total | Sessions | Early Stop | Pooled Comm | Pooled Track | Failed Families |
|---|---|---:|---:|---:|---|---:|---:|---|
| `c1_nop` | Untouched starter workspace (native Harbor `nop`) | **0.0** | 3/4 | 0 | No | n/a | n/a | `causality_replay_and_resources` (`NotImplementedError`) |
| `c2_standalone_bypass` | Analytical proxy in `carriers()` bypassing frozen `bank.f32` | **0.0** | 8/42 | 64 | Yes | 3.869678 | 3.902064 | All 8 families (caught by `integrity_and_antibypass` & `operator_and_physical_invariants`) |
| `c3_decoupled_static` | Full commissioning `X_0`, holds `X_e = X_0` statically | **0.0** | 11/42 | 64 | Yes | 0.006394 | 0.378227 | All 4 regimes, `pooled_sla`, `causality_replay_and_resources` |
| `c4_strong_no_optical` | Full commissioning + thermal `R_e` + 9-shock hydrophone (lag/trans/slip/baseline/impulses), no optical bridge | **0.0** | 11/42 | 216 | Yes | 0.006405 | 0.026935 | All 4 regimes, `pooled_sla`, `causality_replay_and_resources` |
| `c5_strong_no_hydro` | Full commissioning + thermal `R_e` + 9-shock wrapped optical bridge with offset `o`, no hydrophone | **0.0** | 11/42 | 248 | Yes | 0.006457 | 0.034043 | All 4 regimes, `pooled_sla`, `causality_replay_and_resources` |
| `c6_strong_ekf_no_shocks` | Full commissioning + thermal `R_e` + joint hydrophone & optical bridge, Gaussian EKF (`jump=0`, no 9-shock mixture) | **0.0** | 11/42 | 84 | Yes | 0.006465 | 0.081127 | All 4 regimes, `pooled_sla`, `causality_replay_and_resources` |
| `c7_archived_r1_winner` | Archived Round-1 winning `gpt-6.2-sol medium` submission (`HARBOR-SOL62M-R1.json`) | **0.0** | 11/42 | 64 | Yes | 0.006157 | 0.275265 | All 4 regimes, `pooled_sla`, `causality_replay_and_resources` |
| `c8_strong_local_unwrap` | Full commissioning + thermal + 9-shocks + hydrophone + optical bridge, unwrapping optical locally around prior before hydrophone | **0.0** | 41/42 | 304 | No | 0.006456 | 0.014572 | `regime_dropout` (`dropout_tracking = 0.016928 > 0.016275`) |
| `independent_b_ref_full` | Independent Role B reference solver (hydrophone-first joint optical+shock MAP + thermal) | **1.0** | **42/42** | 304 | No | 0.006456 | 0.012943 | None |
| **Harbor `oracle`** | Role A oracle via native Harbor 0.28.0 | **1.0** | **42/42** | 304 | No | 0.006440 | 0.012998 | None |

## 5. Verdict
**`ready_for_c`**: The task and independent hidden verifier satisfy every BME-Bench v1.0 criterion — genuine real-BME-systems fidelity, zero provenance leaks, clean isolation, byte-for-byte replay determinism, `11.2×` timeout margin, `16.07%–50.94%` fair oracle headroom across all 30 continuous SLAs, and 8/8 wrong controls (including multiple strong competent baselines and the archived Round-1 winning strategy) decisively rejected (`reward = 0.0`).
