# Role B Blind Independent Verifier Report (Round 2)

- **Task ID**: `bme-254-ieeejbhi-togs-gaussian-splatting-w` (`T02_BIIP_TECH`, CPU-only 2-core container on `bmebench-base-imaging-gpu:arm64`)
- **Status**: `ready_for_c`
- **Harbor Double Baseline**: `oracle = 1.0` (`46/46` hidden checks passed, `0` exceptions, `106.47 s` verify time, `99.02 MiB` peak RSS), `nop = 0.0` (`10/46` passed, `0` exceptions, `0.51 s`)
- **Wrong Controls**: `7/7` independent wrong controls failed (`reward = 0.0`), including `nop`, standalone bypass, decoupled no-channel/no-flex, archived Round-1 winning strategy, strong no-flex two-bank switching, strong flex static-channel, and an ultra-strong oracle ablation omitting per-frame detector mode switches.

---

## 1. Public Surface & Pre-Check Audit

1. **SHA-256 Integrity**: All 12 public files under `tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/` matched `PUBLIC-HANDOFF.md` bit-for-bit.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper title/author/venue/DOI/arXiv/GitHub leaks and zero local username/hostname/internal-path/mirror leaks. Required upstream third-party Inria 3DGS attribution (`LICENSE.md` and source headers) is preserved.
3. **Environment & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets 2-thread CPU hygiene (`OMP_WAIT_POLICY=PASSIVE`, `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`), and snapshots untouched reference APIs to `/opt/reference_api/`. `task.toml` allocates `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
4. **Real-BME-Systems Authenticity**: Genuine 4D dynamic cerebral angiography (rotational DSA) inverse problem built directly on the upstream 3D Gaussian Splatting codebase (`gaussian_renderer/__init__.py`, `scene/gaussian_model.py`, `utils/general_utils.py`), coupling unobserved residual roll/magnification flex, absolute detector translations, two-bank interleaved opposite-direction readout trails and temporal persistence with abrupt independent mode switches, additive subtraction residuals/streaks/noise, uncertain vessel calibers, and mixed-direction (anterograde + distal collateral + recirculation) contrast passage.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed and written strictly from `/workspace/CONTRACT.md` prior to inspecting `solution/`:

- `test.sh`: Harbor entrypoint (`chmod +x`), enforces 2-thread hygiene, allocates temp build directory with `trap cleanup EXIT`, invokes `verifier_main.py`, and guarantees clean `/logs/verifier/results.json` + `/logs/verifier/reward.txt` even on candidate failure.
- `fast_splat.cpp`: Compiled C++17 (`-O3 -shared -fPIC`) exact float64 splatting renderer implementing `I[v,u] = 1 - prod_i (1 - opacity_i * exp(-q/2) * 1[q <= 25])` in exact input primitive order; verified against pure NumPy to `3.33e-16` max abs error.
- `phantom_gen.py`: Independent 192-study synthetic 4D cerebral angiogram generator (`MASTER_SEED = 2026123102`, `B = 14`, `L = 12`, `N = 168`, `K = 10`, `H = 60`, `base = 0.018`, 48 studies per regime `F in {20, 19, 18, 17}`):
  - Non-self-intersecting 3D bifurcating cerebral vascular tree with exact 2-way coincident junction primitives (`l=0` child coinciding with parent tip), unnormalized nonzero quaternions testing normalization, realistic vessel calibers including 6 thin segments (`scale[:, 1] < 0.75 mm`), and `R_true in [0.70, 1.32]`.
  - Hemodynamic bolus table `P_true in [0, 0.78]` combining smooth asymmetric and log-normal first-passage pulses, transit delay and dispersion along the tree, focal attenuation, late recirculation, distal collateral retrograde fronts (overlapping and dual-peak), and genuine pre-arrival/post-washout quiet regions (`P_true < 0.065`).
  - Unobserved residual similarity transform `M_f = [[1+g_f, -h_f], [h_f, 1+g_f]]` (`|g_f| <= 0.075`, `|h_f| <= 0.12`) with nonzero DC offset, low-frequency flex, jitter, and 1–3 shared slip events with separately signed jumps plus bound saturation; independent detector shifts `D_f in [-2, 2]^2` with drift, jitter, and transient/sustained jumps.
  - Exact two-bank acquisition channel (`r=0` even rows `d=+1`, `r=1` odd rows `d=-1`, 3-tap `[0.45, 0.33, 0.22]` readout trail `a[f,r]`, recursive persistence `b[f,r]`, all 4 sequences in `[0.02, 0.46]` with 1–3 independent abrupt mode switches, drift, and fluctuations), followed by smooth subtraction background (`std in [0.012, 0.019]`), 1–3 signed row/col/oblique streaks (`sigma in [0.45, 0.90]`, `|amp| in [0.065, 0.155]`), and Gaussian read noise (`std in [0.018, 0.026]`).
- `worker_host.py` & `verifier_main.py`: Single isolated Python 3 worker communicating over private `os.pipe()` FDs (`stdin=DEVNULL`, `stdout=PIPE` verified `0` bytes), checking file integrity against `/opt/reference_api/`, original API parity (`project`, `get_covariance(1)`, `get_covariance([0,1,1])`, `opacity_at` at `t in {0, 0.13, 0.5, 0.87, 1}` within `1e-12` abs/rel), blank smoke probe, exact `project -> prepare -> fit` call order and `state` object identity, bit-for-bit scan immutability, output dtype/shape/finiteness/inclusive bounds, round-robin 192-study grading with exact contract early rejection, post-suite repeat determinism (`<= 1e-9`), elapsed wall time (`<= 585 s`), and worker+child peak RSS (`<= 3072 MiB`).

### Hidden Verification Families (8 Families, 46 Total Checks)

| Family | Checks | Scope |
|---|---:|---|
| `F01_integrity_and_contract` | 9 | Required edits differ in bytes, protected files byte-identical, no added files under `utils/`, worker import & bindings, zero stdout |
| `F02_api_parity_and_protocol` | 3 | Original API parity (`1e-12`), blank smoke probe protocol/bounds, full-suite protocol/immutability/bounds |
| `F03_regime_F20_persistence` | 6 | 48 studies (`F=20`) stressing strong two-bank persistence switches (`View, Thin, Change, Width, Motion, Quiet`) |
| `F04_regime_F19_readout_flex_motion` | 6 | 48 studies (`F=19`) stressing two-bank readout switches, flex slips/saturation, and translations |
| `F05_regime_F18_rapid_mixed_flow` | 6 | 48 studies (`F=18`) stressing rapid bolus dynamics and dense distal collateral retrograde fronts |
| `F06_regime_F17_limited_arc_crowding` | 6 | 48 studies (`F=17`) stressing limited rotational arc and tighter 3D vessel crowding |
| `F07_pooled_sla_gate` | 7 | Suite completeness (`192/192`, no early reject) + 6 pooled arithmetic-mean SLA ceilings |
| `F08_determinism_and_resources` | 3 | First-study repeat max abs diff `<= 1e-9`, elapsed wall time `<= 585 s`, peak RSS `<= 3072 MiB` |

---

## 3. Native Harbor 0.28.0 Double Baseline Results

- **Oracle (`harbor run -a oracle`)**: `reward = 1.0`, `46/46` passed, `0` exceptions, `elapsed_sec = 106.47 s` (`5.64x` timeout margin vs `600 s`), `peak_rss = 99.02 MiB`, `repeat_max_diff = 0.0`, `stdout_bytes = 0`.
- **Nop (`harbor run -a nop`)**: `reward = 0.0`, `10/46` passed (`36` failed), `0` exceptions, `elapsed_sec = 0.51 s`, `peak_rss = 31.12 MiB`.

### Oracle Scores vs. Contract Ceilings (All 30 Continuous SLAs)

Minimum oracle headroom across all 30 ceilings is **`+20.94%`** (`F19.Motion`); all 30 continuous SLAs exceed the `>= 15%` fair headroom requirement.

| Regime | View (ceil / hr) | Thin (ceil / hr) | Change (ceil / hr) | Width (ceil / hr) | Motion (ceil / hr) | Quiet (ceil / hr) |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled** | `0.03473` (`0.04719`, **+26.4%**) | `0.07995` (`0.10826`, **+26.1%**) | `0.15060` (`0.23616`, **+36.2%**) | `0.01474` (`0.02557`, **+42.4%**) | `0.04606` (`0.05877`, **+21.6%**) | `0.00678` (`0.00939`, **+27.8%**) |
| **F=20** | `0.03130` (`0.04389`, **+28.7%**) | `0.07364` (`0.10183`, **+27.7%**) | `0.14164` (`0.22394`, **+36.7%**) | `0.01352` (`0.02436`, **+44.5%**) | `0.04391` (`0.05836`, **+24.8%**) | `0.00617` (`0.00900`, **+31.5%**) |
| **F=19** | `0.03231` (`0.04630`, **+30.2%**) | `0.07325` (`0.10685`, **+31.5%**) | `0.14121` (`0.23362`, **+39.6%**) | `0.01281` (`0.02448`, **+47.7%**) | `0.05053` (`0.06392`, **+20.9%**) | `0.00667` (`0.00940`, **+29.0%**) |
| **F=18** | `0.03933` (`0.05615`, **+30.0%**) | `0.09034` (`0.12803`, **+29.4%**) | `0.16206` (`0.26714`, **+39.3%**) | `0.01649` (`0.02738`, **+39.8%**) | `0.04797` (`0.06166`, **+22.2%**) | `0.00742` (`0.01022`, **+27.4%**) |
| **F=17** | `0.03597` (`0.04971`, **+27.6%**) | `0.08258` (`0.11178`, **+26.1%**) | `0.15749` (`0.25220`, **+37.6%**) | `0.01613` (`0.02801`, **+42.4%**) | `0.04182` (`0.05916`, **+29.3%**) | `0.00687` (`0.00997`, **+31.1%**) |

---

## 4. Independent Wrong-Control Discrimination Matrix

All 7 wrong controls were executed in isolated `--cpus=2` Docker containers against the exact frozen `/tests/test.sh` (private control scripts retained under `authoring/.../b-controls/v2_controls/`, never inside `tasks/`). Note that early-rejected controls report optimistic lower bounds (`unprocessed = 0.0`) per `CONTRACT.md` once all 4 regimes exceed `48 * ceiling` on the same metric.

| Control | Description | Reward | Checks Passed | Studies | Early Reject | Failed Families | Binding Failure Detail |
|---|---|---:|---:|---:|---|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `10/46` | `0/192` | No | `8/8` | Unmodified required modules + `NotImplementedError` |
| `ctrl2_standalone_bypass` | Constant bypass breaking `opacity_at` parity & printing stdout | `0.0` | `13/46` | `12/192` | `Motion` | `7/8` | Caught stdout violation, API parity mismatch, and `Motion` early reject (`0.0780 > 0.0588` after only 12 studies) |
| `ctrl3_decoupled_no_channel_no_flex` | Full C++ adjoint L-BFGS-B solver for `(P,R,D,bg)` + Huber streak loss, omitting flex and detector channel | `0.0` | `15/46` | `20/192` | `Width` | `5/8` | Early-rejected at 20/192 on `Width` (`0.0296 > 0.0256` optimistic lower bound across all 4 regimes) |
| `ctrl4_archived_r1_winner_no_flex_single_bank` | Replicates archived Round-1 winning strategy: per-frame single-bank persistence/trail + Huber + smooth bg, no flex & no opposite two-bank switching | `0.0` | `15/46` | `31/192` | `Motion` | `5/8` | Early-rejected at 31/192 on `Motion` (`0.0707 > 0.0588` optimistic lower bound across all 4 regimes) |
| `ctrl5_strong_competent_no_flex_two_bank_switches` | Strong C++ adjoint L-BFGS-B solver with exact two-bank opposite-direction per-frame switches `(a[f,r], b[f,r])` + Huber + bg, omitting only flex `(g,h)` | `0.0` | `15/46` | `31/192` | `Motion` | `5/8` | Early-rejected at 31/192 on `Motion` (`0.0695 > 0.0588` optimistic lower bound across all 4 regimes) |
| `ctrl6_strong_competent_flex_static_ab` | Strong C++ adjoint L-BFGS-B solver with exact per-frame flex `(g,h)` + Huber + bg + static two-bank `(a[r], b[r])`, omitting abrupt detector mode switches | `0.0` | `15/46` | `80/192` | `Motion` | `5/8` | Early-rejected at 80/192 on `Motion` (`0.0664 > 0.0588` optimistic lower bound across all 4 regimes) |
| `ctrl7_ultra_oracle_ablation_static_ab` | Exact oracle architecture (branchwise variable projection `passage()` + 11x11 bg + per-frame flex `(g,h)`) with `(a,b)` constrained to be frame-constant | `0.0` | `15/46` | `123/192` | `Motion` | `5/8` | Early-rejected at 123/192 on `Motion` (`0.0670 > 0.0588` optimistic lower bound across all 4 regimes) |

Every physical mechanism in Round 2 (unobserved roll/magnification flex with slips, two-bank opposite-direction readout trails, temporal persistence, and independent abrupt per-frame detector mode switches) is independently verified to be necessary to achieve `reward = 1.0`.
