# Role B Independent Verifier & Discrimination Report (Round 2)

- **Task ID**: `bme-217-neurips-brainomni-a-brain-foundati` (Theme `T01_BSP`, Stack `neuro-signal`, Round 2)
- **Role B Verdict**: `ready_for_c`
- **Harbor 0.28.0 Native Double Baseline**: `oracle = 1.0` (`0` exceptions, `24.553 s` verifier / `40 s` job), `nop = 0.0` (`0` exceptions, `1.563 s` verifier / `18 s` job)
- **Wrong Controls Failed**: `8 / 8` scored `0.0` (including independent `nop`, `standalone-bypass`, `tamper-frozen`, `decoupled-static`, Role B's independent `strong-competent-baseline`, Role A's archived `strong-competent-baseline`, archived Round 1 winning strategy `r1_winner`, and `full-stream-only` dual-receiver ablation)

---

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

1. **Blind Independence**: The initial hidden verifier (`tests/test.sh`, `tests/grade.py`, `tests/generator.py`, `tests/worker_runner.py`) was designed and built strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or authoring internals. All 11 SHA-256 digests in `PUBLIC-HANDOFF.md` matched byte-for-byte.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs present (`ZERO_LEAKS_FOUND`). `environment/LICENSE` retains only the required upstream institutional MIT notices.
3. **Container & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, copies pristine reference modules into `/opt/array/`, and caps CPU threads to 2 (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`).
4. **Real-BME-Systems Authenticity**: Verified genuine integration with upstream mixed-array spatial/codec modules (`ForwardSolution` inside `device.field`, `BackWardSolution.recover` in `spatial.py`, `EuclideanCodebook`/`RVQ.pack`/`RVQ.decode` in `codec.py`, and time/spectral metrics matching `losses.py`). The task couples a non-stationary mixed EEG + axial-gradiometer + magnetometer physical inverse problem (3D head displacement Jacobian, FIR sensor memory, unlogged simultaneous gain/reference/monitor switches, per-sample common reference, intermittent contact faults, DCT-II prior) with a byte-budgeted dual-receiver 4-stage RVQ problem (full archive + mandatory-prefix backup monitor). `CONTRACT.md` has zero contradictions or ambiguities.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container verifier (no `tests/Dockerfile`):

- **`tests/test.sh`**: Entrypoint creating `/logs/verifier`, capping threads to 2, cleaning up temporary staging dirs via `trap cleanup EXIT`, and guaranteeing valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **`tests/generator.py`**: Independent deterministic 3D spherical-head mixed EEG/MEG physics generator strictly implementing every equation and invariant of `CONTRACT.md`:
  - 16 cortical dipoles (`r_src in [0.46, 0.62]` helmet radii) with mixed tangential/radial orientations and random per-recording 3D rotations.
  - 64 mixed sensors (scalp EEG at `r=0.85` with `jac=0`; axial MEG gradiometers with `r_inner=1.00, r_outer=1.25`; MEG magnetometers at `r=1.00`), analytical Biot-Savart displacement derivatives `jac`, clean full-array within-type mean reference, exact encoding into `(query, gain)` verified against `device.field(query, gain)` to `< 1e-12`, and full assertion audit (`verify_recording_invariants`) on every generated recording.
  - 64 independent scored recordings across 4 regimes (16 per regime) + 3 adversarial `C=64, T=512` boundary recordings + 1 public smoke fixture (`C=12, T=32`).
- **`tests/worker_runner.py`**: Unprivileged `nobody` worker executing in an empty read-only `cwd` (`0555`) with read-only staged modules (`0444`/`0555`) assembled strictly from `/opt/array/*.py` + extracted `# BEGIN EDIT`...`# END EDIT` regions. Uses binary pipe-FD IPC (zero filesystem writes by worker, zero pipe-buffer deadlocks), verifies `stdout == stderr == b""`, verifies input dict `p` and `z` immutability, enforces per-call `30.0 s` wall-clock timeout (including startup on first call) and `<= 3072 MiB` peak RSS.
- **`tests/grade.py`**: Evaluates **7 hidden test families** (`102` total checks for a full pass):
  1. **`integrity_and_contract` (6 checks)**: Byte-identity of frozen `device.py`, `losses.py`, `run.py`, `smoke.py` vs `/opt/array/`; UTF-8/LF, single marker occurrence, byte-identity outside markers, and AST verification of exact method signatures (`def recover(self, p):`, `def pack(self, p, z):`, no defaults/decorators/extra defs) in `spatial.py` and `codec.py`.
  2. **`smoke_and_boundaries` (4 checks)**: Public smoke (`C=12, T=32`) + `boundary_zero_minbudget` (zero signal, `start=0`, `budget=1024`, `tap=0.5`, `lag=4`, exact 6-block switch spacing, 2 sensors/kind on edge blocks), `boundary_extreme_maxstart` (extreme amplitude/reference, 45% faults at std 2.0, clipped `±0.10` displacement, `start=384`, `budget=1536`), and `boundary_sparse_outage` (single-block-only connected channels missing in 3/4 intervals, single-bin narrowband PSD mixed with broadband, switch-straddling `start=136`, `budget=1024`). Checks hard limits (`|Z| <= 10`, legal stages, stage-3 requires stage-2, optional bytes `<= budget`), `p`/`z` purity, empty stdout/stderr, timeout, and RSS.
  3. **`regime_slip` (21 checks)**: 16 rapid head-movement recordings (`rho in [0.50, 0.70]`, `disp_scale in [0.048, 0.060]`) + 5 regime SLA ceilings.
  4. **`regime_ocular` (21 checks)**: 16 strong monitor-pickup recordings (`h in [0.68, 0.80]`, strong Gaussian transients) + 5 regime SLA ceilings.
  5. **`regime_burst` (21 checks)**: 16 persistent multi-block contact-fault + interval-outage recordings (`fault_std in [0.82, 1.98]`, `< 50%` delivered) + 5 regime SLA ceilings.
  6. **`regime_memory` (21 checks)**: 16 strong delayed-response recordings (`tap in [0.28, 0.50]`, `lag in {1..4}` weighted to 2–4) + 5 regime SLA ceilings.
  7. **`pooled_and_determinism` (8 checks)**: 5 pooled arithmetic-mean SLA ceilings (with contract-compliant early rejection after completed regimes 1–3 when zeros for outstanding regimes already exceed a pooled ceiling), post-batch repeat in the persistent worker, fresh isolated process repeat (bit-exact `words` and `|dz| <= 1e-11 + 1e-11|z|`), and global timeout/RSS budget check.

---

## 3. Wrong-Control Discrimination Matrix (`b-controls/run_r2_controls.py`)

All 8 independent and archived wrong controls were executed in Docker (`--rm --cpus=2`, 2-thread caps) against the frozen `tests/` suite. Detailed per-control JSON results are stored privately in `authoring/bme-217-neurips-brainomni-a-brain-foundati/b-controls/r2_*_results.json` and `r2_controls_summary.json`.

| Control | Description | Reward | Pass / Total | Failed Families | Key Failing Metrics |
|---|---|---:|---:|---|---|
| `r2_c1_nop` | Untouched starter workspace | `0.0` | `27 / 42` | 5/7 (all regimes + pooled) | `slip rec_rms=1.0986`, `mae_p=2.3220`, `mae_d=1.9027`, `mae_d0=1.9024` (early reject after `slip`) |
| `r2_c2a_standalone_bypass` | Imports external `/workspace/helper_bypass.py` outside staged modules | `0.0` | `7 / 102` | 6/7 (all execution families) | Fresh read-only staging blocks external module (`ModuleNotFoundError`) |
| `r2_c2b_tamper_frozen` | Modifies frozen `device.py` outside edit region | `0.0` | `5 / 12` | 7/7 (blocked at integrity) | Failed `integrity_and_contract` (`frozen_device.py`) before worker start |
| `r2_c3_decoupled_static` | Static `d=0`, `tap=0`, global OLS `aux`, no switches/faults, scalar RVQ | `0.0` | `27 / 42` | 5/7 (all regimes + pooled) | `slip rec_rms=0.8911`, `mae_p=0.6314`, `mae_f=0.2329`, `mae_d=0.5928`, `mae_d0=0.6707` (early reject after `slip`) |
| `r2_c4a_strong_ind_baseline` | Role B independent strong IRLS + memory + local displacement + joint dual-receiver RVQ on fixed 4-chunk segments (no exact switch detection) | `0.0` | `44 / 62` | 5/7 (all regimes + pooled) | `slip`: `rec_rms=0.2700`, `mae_p=0.2817`, `mae_f=0.1440`, `mae_d=0.1725`; `ocular`: all 5 fail (`rec_rms=0.3395`, `mae_d0=0.2956`); early reject after `ocular` |
| `r2_c4b_archived_strong_baseline` | Archived 14-pass alternating inverse + 10-sweep dual-receiver coordinate encoder (`a-controls/strong_competent_baseline`) | `0.0` | `67 / 82` | 5/7 (all regimes + pooled) | Fails `rec_rms` in every regime (`slip=0.1071`, `ocular=0.1117`, `burst=0.1738`), `mae_d` (`ocular=0.0942`, `burst=0.1313`), and `burst` `mae_p=0.2241`, `mae_f=0.1215`; early reject after `burst` (`LB=0.0981 > 0.082`) |
| `r2_c5_archived_r1_winner` | Archived Round 1 (`round-(k-1)`) winning `gpt-6.2-sol medium` strategy | `0.0` | `27 / 42` | 5/7 (all regimes + pooled) | Fails all 5 metrics on `slip`: `rec_rms=0.4856`, `mae_p=0.3670`, `mae_f=0.1489`, `mae_d=0.3069`, `mae_d0=0.4687` (early reject after `slip`) |
| `r2_c6_full_stream_only` | Full Round 2 oracle inverse + full-stream-only RVQ codec (ignores backup monitor `D0`) | `0.0` | `71 / 82` | 5/7 (all regimes + pooled) | Passes other 4 metrics (`mae_p=0.1483..0.1545`) while failing `mae_d0` on every regime (`slip=0.3544`, `ocular=0.3586`, `burst=0.3608` vs `0.271`; early reject `LB=0.2684 > 0.264`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Reward | Harbor Exceptions | Cases Passed | Verifier Runtime | Job Runtime | Max Call Time (`<=30s`) | Peak Worker RSS (`<=3072 MiB`) | Timeout Safety Margin (`600s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `1.0` | `0` | `102 / 102` | `24.553 s` | `40 s` | `1.208 s` (`24.8×`) | `555.9 MiB` (`18.1%`) | `24.4×` (`>= 4×`) |
| `nop` | `0.0` | `0` | `27 / 42` | `1.563 s` | `18 s` | `1.106 s` | `500.8 MiB` | — |

### Oracle Continuous SLA Headroom Table (Harbor `oracle` Run)

All 5 pooled metrics and all 20 regime metrics pass with `>= 15.0%` fair oracle headroom; binding pooled axes lie squarely in the `16.6%–21.5%` sweet spot:

| Metric | Pooled (`limit`) | Slip (`limit`) | Ocular (`limit`) | Burst (`limit`) | Memory (`limit`) |
|---|---|---|---|---|---|
| `rec_rms` (Stacked RMS) | `0.06839 <= 0.0820` (**+16.60%**) | `0.06204 <= 0.0785` (**+20.97%**) | `0.06702 <= 0.0855` (**+21.61%**) | `0.07225 <= 0.0870` (**+16.95%**) | `0.07223 <= 0.0850` (**+15.02%**) |
| `mae_p` (Full-field MAE) | `0.17012 <= 0.2100` (**+18.99%**) | `0.16524 <= 0.2140` (**+22.79%**) | `0.17056 <= 0.2140` (**+20.30%**) | `0.17167 <= 0.2140` (**+19.78%**) | `0.17301 <= 0.2140` (**+19.16%**) |
| `mae_f` (Spectrum MAE) | `0.09268 <= 0.1180` (**+21.46%**) | `0.08933 <= 0.1210` (**+26.17%**) | `0.09227 <= 0.1210` (**+23.75%**) | `0.09581 <= 0.1210` (**+20.82%**) | `0.09329 <= 0.1210` (**+22.90%**) |
| `mae_d` (Archive diff.) | `0.06082 <= 0.0760` (**+19.97%**) | `0.05566 <= 0.0780` (**+28.64%**) | `0.05964 <= 0.0780` (**+23.54%**) | `0.06500 <= 0.0800` (**+18.76%**) | `0.06300 <= 0.0800` (**+21.26%**) |
| `mae_d0` (Monitor diff.) | `0.19723 <= 0.2640` (**+25.29%**) | `0.19076 <= 0.2710` (**+29.61%**) | `0.19549 <= 0.2710` (**+27.86%**) | `0.20275 <= 0.2710` (**+25.19%**) | `0.19994 <= 0.2710` (**+26.22%**) |

## 5. Hygiene Cleanup Confirmation

- Temporary manual verification Docker image `bmebench-b-bme-217-neurips-brainomni-a-brain-foundati:verify` was removed via `docker rmi -f`, and `docker ps -a` confirmed zero orphaned containers.
- Wrong-control scripts and artifacts live strictly under `authoring/bme-217-neurips-brainomni-a-brain-foundati/b-controls/`; `tasks/bme-217-neurips-brainomni-a-brain-foundati/tests/` contains only `test.sh`, `grade.py`, `generator.py`, and `worker_runner.py`.
