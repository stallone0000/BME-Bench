# Role B Blind Independent Grader & Verification Report · Round 1

- **Task ID**: `bme-312-ieeetmi-patient-adaptive-echocardi` (`T02_BIIP_TECH`, CPU-only on `bmebench-base-imaging-gpu:arm64`)
- **Status**: `ready_for_c`
- **Harbor 0.28.0 Native Double Baseline**: `oracle = 1.0` (`0` exceptions, `46.28 s` verifier runtime, `363.54 MiB` peak RSS), `nop = 0.0` (`0` exceptions, `0.44 s`)
- **Wrong Controls Failed**: `6 / 6` scored `0.0` (including untouched `nop`, monkey-patching `standalone_bypass`, naive `decoupled_static`, independent classical `strong_competent`, archived Round 0 winning strategy `r0_winner`, and strong nonrigid optical-flow baseline `strong_nonrigid`)

---

## 1. Strict Blind Pre-Check & Authenticity Audit

Verified strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to inspecting `solution/`:

1. **Day-1 Anonymity & Zero Provenance Leaks**:
   - SHA-256 checksums of all 10 public files match `PUBLIC-HANDOFF.md` bit-for-bit.
   - Zero paper titles, author names, venues, DOIs, arXiv IDs, GitHub/GitLab URLs, local usernames, hostnames, internal paths, mirror URLs, symlinks, or archives in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
2. **Container & Environment Compliance**:
   - `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
   - `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
3. **Real-BME-Systems Authenticity**:
   - Executes directly through the upstream sequential Bayesian active-sensing echocardiography architecture (`Scanner`, `recover`, `FrameBuffer`, `fifo_shift`, `beliefs_to_recovered_frame`, `hard_projection`, `pairwise_pixel_gaussian_error`, `pixelwise_entropy`).
   - `CONTRACT.md` specifies exact geometry, 450 ms cardiac timing, dual-path receiver observation model, immutable module rules, deterministic seeding, and all six quantitative loss definitions and ceilings with zero ambiguity or contradiction.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-312-ieeetmi-patient-adaptive-echocardi/tests/`)

No `tests/Dockerfile` is used; Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh`:

- `tests/test.sh`: Sets thread limits (`=2`), creates a temp dir cleaned via `trap cleanup EXIT`, runs `/tests/verifier.py` offline (`allow_internet = false`), and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on hard candidate crashes.
- `tests/synth_cines.py`: Independent causal frame-by-frame apical cardiac ultrasound cine generator (future frames do not exist in memory during `Scanner.step`) covering 8 distinct clinical/physical regimes (10 independent cines each = 80 scored cines) plus 6 adversarial boundary/interface cines.
- `tests/verifier.py`: Enforces every physical, interface, anti-tamper, causality, determinism, memory, runtime, and quantitative SLA check across **13 verification families (69 checks total)**:

| Family | Checks | Scope & Enforcement |
|---|---:|---|
| `F01_integrity_and_antibypass` | 5 | Exact SHA-256 verification of immutable `agent.py`, `buffer.py`, `entropy.py`, `CONTRACT.md`, `smoke.py`; presence/non-symlink check on `perception.py` & `selection.py`; pre- and post-run anti-monkeypatch reference identity checks on all core scanner/buffer/entropy symbols; exact 18-call-per-cine execution count verification. |
| `F02_boundary_and_edge_cases` | 6 | Interface & invariant checks on all-zero (`M=0`), all-one, constant mid-gray with alternating saturated fast path (`Y=0/1`), static anatomy with exact `0.0/1.0` columns, abrupt `t=9` scene discontinuity, and binary checkerboard inputs. Checks shape `(4,96,96,3)`, `float64`, finiteness, `[0,1]`, exact slots `0 & 1` history, exact `H` projection on all 4 particles, read-only input preservation, 12 distinct integer lines in `0..95`, and max gap `<= 7` including ends on every call (`t=1..18`). |
| `F03_determinism_causality_isolation` | 2 | Fresh-instance bit-for-bit determinism across an intervening unrelated cine (zero cross-case state) + strict shared-prefix (`t=0..9`) zero-lookahead invariance under divergent futures (`t=10..18`). |
| `R1_standard_apical` | 6 | 10 cines: baseline apical 4-chamber contraction, drift, clutter, receiver jumps. |
| `R2_rapid_contraction_torsion` | 6 | 10 cines: brisk systolic contraction, rotational torsion, active mitral leaflets. |
| `R3_probe_drift_step` | 6 | 10 cines: sustained probe translation with abrupt mid-cine probe displacements (`~1` sample). |
| `R4_moving_shadow_tgc` | 6 | 10 cines: moving real distal acoustic shadow (`0.13–0.19`) + sector depth brightness shift in `X` vs opposing fast-path TGC. |
| `R5_receiver_jumps_clipping` | 6 | 10 cines: 3–4 joint `(a, b, c)` jumps near contract extremes (`a in [0.65, 1.35]`, `|b0|<=0.128`, `|c0|<=0.098`) causing clipping/saturation. |
| `R6_clustered_clutter_suppression` | 6 | 10 cines: 2–3 moving angular bands of strong signed clutter/suppression (`|A| <= 0.25`) + elevated read noise (`sigma_n = 0.0078`). |
| `R7_speckle_decorr_fluctuation` | 6 | 10 cines: elevated correlated speckle decorrelation and intrinsic log-amplitude fluctuations. |
| `R8_combined_adversarial` | 6 | 10 cines: simultaneous brisk motion, probe step, moving distal shadow, receiver jumps, and clutter bands. |
| `F12_pooled_80cine_sla` | 6 | Pooled 80-cine evaluation against all 6 contract pooled ceilings (exact DP for optimal 4-line coverage `M`, square root once after pooling). |
| `F13_resource_and_memory_budget` | 2 | Peak RSS/VmHWM `<= 3072 MiB` and total runtime `<= 580 s`. |

---

## 3. Discrimination Control Matrix (All 6 Wrong Controls Scored `0.0`)

Private control implementations live under `authoring/bme-312-ieeetmi-patient-adaptive-echocardi/b-controls/` (and archived Round 0 winner under `a-controls/r0_winner/`):

| Control | Pass / Total | Failed Families | Reward | Image | Fast Rec. | Motion | Ref. Regret | Refresh | Interval | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Contract Pooled Ceiling** | — | — | — | **0.0284** | **0.0275** | **0.0249** | **0.1870** | **0.8900** | **0.0950** | **600 s** |
| `c1_nop` (starter workspace) | `7 / 24` | 11 | **0.0** | — | — | — | — | — | — | 0.33 s |
| `c2_standalone_bypass` (monkey-patch + static) | `21 / 69` | 10 (`F01` + 9) | **0.0** | 0.10153 | 0.11078 | 0.02425 | 0.79821 | 5.50000 | 0.67446 | 6.16 s |
| `c3_decoupled_static` (raw fast interp + comb) | `15 / 69` | 9 | **0.0** | 0.09160 | 0.07362 | 0.03406 | 0.79821 | 5.50000 | 0.52483 | 6.11 s |
| `c4_strong_competent` (rigid shift + Huber-IRLS + DP `H` + greedy `F`) | `15 / 69` | 9 | **0.0** | 0.07342 | 0.06460 | 0.04831 | 0.27064 | 1.43173 | 0.28883 | 28.33 s |
| `c5_r0_winner` (archived Round 0 winning strategy) | `15 / 69` | 9 | **0.0** | 0.07123 | 0.08751 | 0.05704 | 0.76770 | 2.66117 | 0.32741 | 68.37 s |
| `c6_strong_nonrigid` (nonrigid flow + sequential Huber calibration) | `44 / 69` | 9 | **0.0** | 0.02786 | 0.02670 | 0.02181 | **0.29931** | **1.08044** | **0.10126** | 25.58 s |
| **Harbor `oracle` (reference solution)** | **`69 / 69`** | **0** | **1.0** | **0.02281** | **0.02099** | **0.02050** | **0.14768** | **0.70221** | **0.07973** | **46.28 s** |

Notes on strong baseline discrimination:
- `c4_strong_competent` fails all 6 pooled metrics and all 8 regimes (`54 / 69` failed checks).
- `c5_r0_winner` (the exact archived Round 0 winning strategy) fails all 6 pooled metrics and all 8 regimes (`54 / 69` failed checks).
- `c6_strong_nonrigid` (an ultra-strong nonrigid optical-flow + robust sequential calibration baseline) fails `25 / 69` checks across all 8 regimes and the pooled SLA, exceeding pooled ceilings on `reference_regret` (`-60.1%`), `refresh` (`-21.4%`), and `interval` (`-6.6%`) as well as per-regime `image`, `fast_recovery`, `reference_regret`, `refresh`, and `interval`.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Audit

- **Oracle job**: `synth/b-verify-jobs/bme-312-ieeetmi-patient-adaptive-echocardi-oracle` -> `reward = 1.0`, `0` exceptions, total Harbor job time `66 s`, verifier runtime **`46.28 s`** (`12.96×` headroom against `verifier.timeout_sec = 600.0 s`, exceeding the `>= 4×` requirement), peak RSS **`363.54 MiB`** (`<= 3072 MiB`).
- **NOP job**: `synth/b-verify-jobs/bme-312-ieeetmi-patient-adaptive-echocardi-nop` -> `reward = 0.0`, `0` exceptions, total Harbor job time `21 s`, verifier runtime `0.44 s`.

### Pooled & Worst-Regime Oracle Headroom Table

All 6 pooled margins lie in **`16.07% – 23.66%`** and all 6 worst-regime margins lie in **`16.91% – 24.57%`** (every single continuous SLA axis exceeds the `>= 15%` fair headroom requirement):

| Axis | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime Oracle | Regime Ceiling | Worst-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Image | 0.022811 | 0.0284 | **+19.68%** | 0.023465 | 0.0298 | **+21.26%** | `R5_receiver_jumps_clipping` |
| Fast recovery | 0.020993 | 0.0275 | **+23.66%** | 0.021498 | 0.0285 | **+24.57%** | `R2_rapid_contraction_torsion` |
| Motion | 0.020497 | 0.0249 | **+17.68%** | 0.021089 | 0.0258 | **+18.26%** | `R5_receiver_jumps_clipping` |
| Reference regret | 0.147677 | 0.1870 | **+21.03%** | 0.157222 | 0.1930 | **+18.54%** | `R4_moving_shadow_tgc` |
| Refresh | 0.702205 | 0.8900 | **+21.10%** | 0.708854 | 0.9120 | **+22.27%** | `R3_probe_drift_step` |
| Interval | 0.079730 | 0.0950 | **+16.07%** | 0.082675 | 0.0995 | **+16.91%** | `R5_receiver_jumps_clipping` |

### Docker Hygiene

Temporary verification image `bmebench-b-bme-312-ieeetmi-patient-adaptive-echocardi:verify` was removed (`docker rmi -f`) and zero orphaned containers remain.
