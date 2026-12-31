# Role B Blind Independent Verifier Report (`bme-217-neurips-brainomni-a-brain-foundati`, Round 1)

## 1. Pre-Check & Authenticity Audit
- **Blind independence**: The complete hidden verifier (`tests/test.sh`, `tests/verifier.py`, `tests/generator.py`, `tests/worker_runner.py`) and all 7 independent blind controls were designed, implemented, and executed strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 anonymity & provenance**: Regex audit over `instruction.md`, `task.toml`, `environment/**`, and `tests/**` returned zero provenance, paper/venue/URL, username, hostname, or internal path leaks. All 11 public file SHA-256 digests match `PUBLIC-HANDOFF.md` identically.
- **Dockerfile & base image**: Uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and preserves immutable module copies in `/opt/array/`.
- **Real-BME-systems authenticity**: Genuine coupled multi-modal EEG/MEG spatial-temporal source reconstruction and rate-constrained RVQ telemetry built directly on upstream `ForwardSolution`, `BackWardSolution`, `EuclideanCodebook`, `RVQ`, and `losses.py`.
- **Contract precision**: `CONTRACT.md` is unambiguous and internally consistent on measurement physics, switch/mismatch normalization, DCT-II prior, RVQ packet grammar, evaluation metrics, boundary tests, and repeatability tolerances (`1e-11`).

## 2. Independent Hidden Verifier Architecture (`tasks/bme-217-neurips-brainomni-a-brain-foundati/tests/`)
- **Main-container Harbor 0.28.0 layout**: `test.sh` (`chmod +x`), `verifier.py`, `generator.py`, `worker_runner.py` (no `tests/Dockerfile`, offline execution, `trap cleanup EXIT`, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- **Integrity & anti-bypass staging (`integrity` family)**:
  - Verifies `/workspace/device.py`, `/workspace/losses.py`, `/workspace/run.py` are byte-identical to `/opt/array/`.
  - Verifies `/workspace/spatial.py` and `/workspace/codec.py` are valid UTF-8 with `\n` line endings and byte-identical to `/opt/array/` outside `# BEGIN EDIT` ... `# END EDIT`.
  - AST-validates both edit regions (only comments/blanks before 4-space `def recover(self, p)` / `def pack(self, p, z)`, single `FunctionDef`, no decorators/defaults/varargs).
  - Assembles a read-only staged worker directory from `/opt/array/` plus only the two validated edit regions so edits elsewhere in `/workspace` have zero effect.
- **Non-root isolated worker & purity checks (`worker_runner.py`)**:
  - Drops privileges to `nobody` (65534:65534), read-only empty `cwd`, `HOME=/nonexistent`, `TMPDIR=/nonexistent`, binary pipe IPC separate from stdout/stderr.
  - Enforces 30 s per-call timeout (including startup on the first call), peak RSS `<= 3072 MiB` (`VmHWM`/`ru_maxrss`), zero stdout/stderr output (Python + OS fds 1/2), zero input array mutation (including `p['L']`), and Python audit-hook enforcement against subprocesses, networking, file writes, and reads of `/tests`, `/workspace`, `/logs`, `/root`, `/data` while leaving benign standard runtime reads (`/proc/self/maps`, `/usr`, `/lib`, `/opt`) intact.
- **Hidden workload families (100 total scored/verified check cases across 13 families)**:
  1. `integrity` (1 case): Byte-identity + AST edit-region validation.
  2. `interface` (1 case): Public `C=12, T=32` smoke shape check in isolated worker.
  3. **8 Distinct Adversarial Biomedical Regimes** (10 independent recordings each = 80 per-recording hard-limit/purity checks + 8 regime SLA checks covering 40 regime thresholds + 5 pooled SLA checks):
     - `regime_0_baseline_multimodal`: Balanced EEG/axial-grad/mag 3D dipole array (`row_scale=1.13`), 2 switches, moderate mismatch/taps/faults/erasures, budget 1280–1472.
     - `regime_1_severe_ref_coupling`: Extreme common-reference amplitude (`amp 11–15`, `bb 6–9`, `b_a 0.16–0.20`), 3 switches.
     - `regime_2_heavy_gain_switches`: Extreme signal-path gain jumps (`b_g 0.27–0.31`), 3 switches with a switch forced inside `[start, start+128)`.
     - `regime_3_burst_contact_faults`: High-density multi-block burst contact faults (28–36% of delivered blocks, std 1.0–2.0).
     - `regime_4_long_memory_erasure`: High sensor memory (`tap 0.35–0.50`, `lag 2–4`) + heavy erasures (20–27%) including connected sensors dropped across entire intervals.
     - `regime_5_narrowband_spectral_overlap`: Overlapping narrowband neuro rhythms with exact spectral zeros out-of-band + tight budget (1088–1248).
     - `regime_6_tight_budget_diff_playback`: Tightest byte budget (1024–1120) + high background noise (`sigma 0.052–0.086`).
     - `regime_7_compound_adversarial`: Simultaneous 3 switches (overlapping playback window), high `b_g`/`b_a`, high reference, strong memory (`tap 0.24–0.42`, `lag 2–4`), burst faults + erasures, mid-tight budget (1152–1312).
  4. `boundary` (3 cases, hard limits & purity only):
     - `boundary_0_extreme_min_budget`: `budget=1024`, `start=0`, max `b_g=0.31`, `b_a=0.20`, `tap=0.5`, `lag=4`, `sigma=0.098`, 44% burst faults (`std=2.0`), sparse PSD.
     - `boundary_1_min_connectivity_max_start`: `budget=1536`, `start=384`, exact contract minimum of 2 delivered sensors per kind in block 0, full-interval drops, `sigma=0.025`.
     - `boundary_2_zero_tap_sparse_psd`: `tap=0.0`, `lag=1`, `budget=1024`, zero-heavy sparse PSD, `sigma=0.098`.
  5. `repeatability` (2 cases): Reference recording re-evaluated after the entire scored+boundary batch in the same worker (statelessness) and in a fresh worker process (determinism), checking exact `words` equality and `Z` within `rtol=1e-11, atol=1e-11`.

## 3. Wrong-Control Discrimination Matrix (All 10 Controls Failed `0.0`)

Private control scripts and results are archived under `authoring/bme-217-neurips-brainomni-a-brain-foundati/b-controls/`.

| Control | Category | Reward | Cases Pass/Total | Regimes Failed | Pooled `rms_z` (<=0.068) | Pooled `rms_h` (<=0.0575) | Pooled `mae_p` (<=0.183) | Pooled `mae_f` (<=0.106) | Pooled `mae_d` (<=0.060) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c1_nop` | Untouched starter workspace | **0.0** | 87/100 | 8/8 | 1.00526 | 1.10441 | 2.28524 | 0.47507 | 2.06398 |
| `c2a_bypass_tamper_run` | Standalone bypass (`run.py` tampered) | **0.0** | 0/1 | N/A (blocked) | — | — | — | — | — |
| `c2b_bypass_purity` | Purity bypass (stdout + input mutation) | **0.0** | 1/95 | 8/8 | — | — | — | — | — |
| `c3_decoupled_static` | Naive CAR, static `g=1,a=1`, no memory/switches, scalar RVQ | **0.0** | 87/100 | 8/8 | 1.00526 | 1.10441 | 0.89891 | 0.34136 | 0.83242 |
| `c4a_strong_rec_scalar_rvq` | Strong alternating switch/ref/IRLS/mem/g/DCT-MAP + budget scalar RVQ | **0.0** | 87/100 | 8/8 | 0.18164 | 0.17471 | 0.20686 | 0.10783 | 0.16728 |
| `c4b_strong_no_g_joint_rvq` | Strong 2-step recovery (static `g=1`) + joint cross-source CD RVQ | **0.0** | 87/100 | 8/8 | 0.20067 | 0.19262 | 0.20518 | 0.10745 | 0.14638 |
| `c4c_strong_full_joint_cd` | Strong alternating classical recovery + joint cross-source CD RVQ | **0.0** | 88/100 | 8/8 | 0.18164 | 0.17471 | 0.19751 | 0.10455 | 0.13182 |
| `archived/r0_winner` | Archived Round-0 winning strategy | **0.0** | 57/63 | 5/5 (early-stopped) | failed (early-stop) | failed | failed | failed | failed |
| `archived/strong_competent_baseline` | Strong competent classical/coupled baseline | **0.0** | 94/100 | 3/8 | **0.06981** | **0.06512** | 0.14963 | 0.08266 | **0.06421** |
| `archived/event_agnostic` | Oracle `recover` + event-agnostic `pack` | **0.0** | 91/100 | 8/8 | 0.05000 | 0.04671 | 0.13526 | 0.07353 | **0.13434** |

- All 10 wrong controls score `0.0`.
- The strongest competent baseline (`archived/strong_competent_baseline`) fails **3 competing pooled axes** (`rms_z`, `rms_h`, `mae_d`) and **3 distinct regimes**.
- The archived Round-0 winning strategy (`archived/r0_winner`) fails decisively (`0.0`, failing every completed regime on 4 metrics before early-exit).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `100/100` checks passed.
  - Verifier runtime: `29.231 s` (`verifier.timeout_sec = 600.0 s` = **20.5x** oracle verify time).
  - Peak single-call latency: `2.0238 s` (`<= 30.0 s`), peak worker RSS: `588.49 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `87/100` checks passed (fails all 8 regime SLAs and all 5 pooled SLAs), verifier runtime `7.249 s`.

### Oracle Pooled Headroom (All 5 Axes >= 18.8%)

| Metric | Oracle Pooled | Contract Limit | Oracle Headroom |
| --- | ---: | ---: | ---: |
| `rms_z` | 0.049995 | 0.068000 | **26.5%** |
| `rms_h` | 0.046711 | 0.057500 | **18.8%** |
| `mae_p` | 0.139878 | 0.183000 | **23.6%** |
| `mae_f` | 0.078050 | 0.106000 | **26.4%** |
| `mae_d` | 0.048305 | 0.060000 | **19.5%** |

### Oracle Per-Regime Headroom (All 40 Axes >= 19.0%)

| Regime | `rms_z` (<=0.088) | `rms_h` (<=0.074) | `mae_p` (<=0.190) | `mae_f` (<=0.113) | `mae_d` (<=0.068) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `regime_0_baseline_multimodal` | 0.0401 (54.5%) | 0.0395 (46.6%) | 0.1358 (28.5%) | 0.0758 (32.9%) | 0.0444 (34.7%) |
| `regime_1_severe_ref_coupling` | 0.0475 (46.0%) | 0.0473 (36.0%) | 0.1327 (30.1%) | 0.0730 (35.4%) | 0.0490 (28.0%) |
| `regime_2_heavy_gain_switches` | 0.0495 (43.7%) | 0.0450 (39.3%) | 0.1367 (28.1%) | 0.0772 (31.7%) | 0.0464 (31.7%) |
| `regime_3_burst_contact_faults` | 0.0558 (36.6%) | 0.0489 (33.9%) | 0.1364 (28.2%) | 0.0763 (32.5%) | 0.0495 (27.2%) |
| `regime_4_long_memory_erasure` | 0.0591 (32.8%) | 0.0551 (25.6%) | 0.1301 (31.5%) | 0.0706 (37.5%) | 0.0526 (22.7%) |
| `regime_5_narrowband_spectral_overlap` | 0.0425 (51.7%) | 0.0424 (42.7%) | 0.1531 (19.4%) | 0.0859 (24.0%) | 0.0457 (32.7%) |
| `regime_6_tight_budget_diff_playback` | 0.0560 (36.3%) | 0.0518 (30.0%) | 0.1539 (19.0%) | 0.0875 (22.6%) | 0.0509 (25.1%) |
| `regime_7_compound_adversarial` | 0.0494 (43.9%) | 0.0437 (40.9%) | 0.1403 (26.2%) | 0.0782 (30.8%) | 0.0479 (29.6%) |

## 5. Verdict
`ready_for_c` — Independent blind verifier verified on native Harbor 0.28.0 (`oracle=1.0`, `nop=0.0`, `0` exceptions, `>= 18.8%` pooled headroom and `>= 19.0%` per-regime headroom across all 45 continuous SLAs, `10/10` wrong controls including `r0_winner` and `strong_competent_baseline` fail `0.0`).
