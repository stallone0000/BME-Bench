# Role B Blind Independent Verification Report — `bme-282-miccai-samed-2-selective-memory-en`

**Verdict:** `ready_for_c` (`harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `wrong_controls_failed = 5/5`, `oracle_verify_sec = 47.011`)

---

## 1. Pre-Check Summary (Strict Blind Phase)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited **before** inspecting `solution/` or running `oracle`:

- **Day-1 Anonymity & Provenance Hygiene:** PASS. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 9 public file SHA-256 hashes match `PUBLIC-HANDOFF.md`.
- **Container & Base Image:** PASS. `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64` with default root user and `PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity:** PASS. The task preserves the real upstream PyTorch `TemporalAdapter` (`adapter.py`) and selective memory bank operations `select_memory_by_similarity_and_iou` / `update_memory_bank` (`bank.py`) wired through the streaming one-frame-at-a-time inference path (`stream.py`).
- **Contract Clarity:** `CONTRACT.md` unambiguously defines the polar grid (`48` circular angles, `48` radial mm with zero half-pixel offset), streaming clock (`33` frames, `50 ms`, `phase in [0, 1]` float32), bounded 8-slot / top-3 read memory bank, hard geometry constraints (`float64` on `float32` outputs, zero tolerance), radial/angular/temporal gain changes, heterogeneous exterior contrast polarity, non-conserved wall area, and exact 5-metric scoring across 12 regimes (10 studies × 32 scored frames = 320 frames per regime).

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-282-miccai-samed-2-selective-memory-en/tests/`)

Frozen strictly from `CONTRACT.md` before inspecting `solution/`:

- **Files:** `tests/test.sh`, `tests/verify.py`, `tests/phantom.py`, and pristine `tests/ref/{adapter.py,bank.py,stream.py}`.
- **Fresh Unseen Seeds:** `verify.py` evaluates all 120 studies using unseen `master_seed=20261231` and all 5 adversarial edge studies using unseen `master_seed=20261999`, preventing any seed-specific tuning from prior rounds.
- **Fresh Isolation, Zero-Lookahead & Purity Enforcement:** `verify.py` checks byte-for-byte immutability of fixed source outside `# BEGIN EDIT` / `# END EDIT` in `/workspace/adapter.py` and `/workspace/bank.py`, copies ONLY those two files alongside pristine `tests/ref/stream.py` into a clean temp directory, and streams frames **one frame at a time** over stdin/stdout (reading contour `t` before sending frame `t+1`). Hook-level purity tests interleave both distinct-`t` (`t=12 -> t=15 -> t=12`) and same-`t` (`t=12_A -> t=12_B -> t=12_A`) calls across studies and verify caller-owned input arrays are never mutated in place.
- **8 Weighted Hidden Families (89 Total Cases):**
  1. `F0_integration_and_anti_bypass` (3 cases): fixed-source marker checks for `adapter.py`/`bank.py`, plus instrumented upstream PyTorch call-count probe (`TemporalAdapter.forward == 33`, `select_memory_by_similarity_and_iou == 32`, `update_memory_bank == 33`).
  2. `F1_purity_determinism_and_causality` (4 cases): zero-lookahead 1-frame pipe streaming, cross-study isolation bit-for-bit determinism (`Study A -> Study B -> Study A`), direct hook-level purity + input immutability (`rank`, `decode`, `eviction` in `torch.inference_mode()`), and workspace cleanliness + peak RSS `<= 3 GiB`.
  3. `F2_edge_cases_and_hard_geometry` (5 cases): `E0` exact `phase = 0.0 / 1.0` wraparound + fully swapped hints (`hint[0] > hint[1]`), `E1` extreme out-of-bounds jagged hints (`[-15, 85]` mm), `E2` extreme unclipped gain (`> 2.5`) & dim (`0.15`), `E3` near-boundary tight thin wall (`3.0 mm`), `E4` severe transient multi-frame darkout.
  4. `F3_clinical_regimes_anatomical` (24 cases): Regimes 0–3 (`R00_nominal_baseline`, `R01_papillary_intracavitary`, `R02_exterior_bright_interface`, `R03_regional_wall_motion`) — hard geometry + 5 metrics each.
  5. `F4_clinical_regimes_kinematic` (12 cases): Regimes 4–5 (`R04_center_motion_drift`, `R05_slice_migration`).
  6. `F5_clinical_regimes_acquisition` (24 cases): Regimes 6–9 (`R06_localized_signal_loss`, `R07_spatial_gain_unclipped`, `R08_heavy_noise_blur`, `R09_motion_ghosts`).
  7. `F6_clinical_regimes_proposals_and_compound` (12 cases): Regimes 10–11 (`R10_adversarial_proposals`, `R11_compound_stress`).
  8. `F7_pooled_quantitative_sla` (5 cases): Unweighted mean across all 12 regime means for all 5 contract metrics.

---

## 3. Independent Wrong-Control Matrix (`b-controls/`, Private)

All 5 independent wrong controls were executed against the frozen `/tests/test.sh` inside clean `--rm --cpus=2` containers (with 2-thread caps):

| Control | Description | Reward | Cases Passed | Families Failed | Pooled Metrics (`dice / tail / cav / wall / mot`) |
|---|---|---:|---:|---|---|
| `01_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 3 / 89 | F0–F7 (8/8) | No output (crashes cleanly on `t=1`) |
| `02_standalone_bypass` | Replaces `/workspace/stream.py`, drops `bypass_tracker.py`, tampers outside `# BEGIN EDIT` | **0.0** | 1 / 3 | F0 (early fail) | Blocked at fixed-source check (`0.00s`) |
| `03_decoupled_static` | Valid markers; hard-geometry projection + circular smoothing of `hint`, default bank | **0.0** | 24 / 89 | F3–F7 (5/8) | `0.1823 / 3.153 / 0.1628 / 0.1415 / 0.6901` (5/5 pooled fail) |
| `04_strong_competent_baseline` | Valid markers; recency/FIFO bank + classical parabolic subpixel radial gradient + EWMA + hint fusion + exact hard-geometry projection | **0.0** | 24 / 89 | F3–F7 (5/8) | `0.0759 / 1.975 / 0.0394 / 0.0862 / 0.3220` (5/5 pooled fail) |
| `05_strong_profile_phase_baseline` | Valid markers; phase-aware + recency selective memory + phase-stratified quality eviction + constant-velocity & phase-matched prior + locally normalized bidirectional subpixel edge detection + Fourier smoothing + exact hard geometry | **0.0** | 40 / 89 | F3–F7 (5/8) | `0.0409 / 1.199 / 0.0166 / 0.0375 / 0.2043` (5/5 pooled fail, 61%–135% above ceilings) |

Controls `03`, `04`, and `05` cleanly pass `F0` (3/3), `F1` (4/4), and `F2` (5/5), and fail decisively across all 5 clinical/acquisition/pooled quantitative families (`F3`–`F7`), demonstrating strong discrimination even against a clean, bug-free phase-aware classical tracker.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via the exact Harbor 0.28.0 commands (`harbor run -e docker -a oracle` and `-a nop`):

| Run | Harbor Reward | Exceptions | Total Runtime | Verifier Elapsed | Timeout Margin | Peak RSS | Cases Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `harbor ... -a oracle` | **1.0** | 0 | 63 s | 47.011 s | `12.76×` (`600s` limit) | 562.2 MiB | **89 / 89** (`F0`–`F7`: 8/8 PASS) |
| `harbor ... -a nop` | **0.0** | 0 | 34 s | 17.506 s | `34.27×` | 0.0 MiB | **3 / 89** (`F0`–`F7`: 0/8 PASS) |

### Exact Oracle vs Strong-Baselines vs Contract Ceiling Table (Unseen Seed `20261231`)

| Metric | Contract Pooled Ceiling | `04_strong_competent_baseline` | `05_strong_profile_phase_baseline` | Role A `oracle` (Harbor) | Oracle Pooled Headroom | Worst R0–10 Regime Headroom | R11 Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wall_dice` | `0.02285` | `0.07586` (FAIL) | `0.04093` (FAIL) | **`0.01673`** (PASS) | **`+26.78%`** | `+32.9%` (`R03`) | `+30.4%` |
| `tail_mm` | `0.51000` | `1.97471` (FAIL) | `1.19877` (FAIL) | **`0.36668`** (PASS) | **`+28.10%`** | `+28.5%` (`R03`) | `+38.8%` |
| `cavity_area` | `0.00800` | `0.03942` (FAIL) | `0.01656` (FAIL) | **`0.00669`** (PASS) | **`+16.43%`** | `+28.3%` (`R01`) | `+17.6%` |
| `wall_area` | `0.01990` | `0.08624` (FAIL) | `0.03755` (FAIL) | **`0.01396`** (PASS) | **`+29.85%`** | `+56.5%` (`R08`) | `+48.2%` |
| `motion_mm` | `0.12700` | `0.32199` (FAIL) | `0.20431` (FAIL) | **`0.09977`** (PASS) | **`+21.44%`** | `+25.6%` (`R08`) | `+23.4%` |

### Role A Oracle Per-Regime Breakdown (All 60 Regime Checks PASS, `>= 17.6%` Headroom)

| Regime | `wall_dice` | `tail_mm` | `cavity_area` | `wall_area` | `motion_mm` |
|---|---:|---:|---:|---:|---:|
| `R00_nominal_baseline` | 0.0135 | 0.298 | 0.0043 | 0.0121 | 0.0952 |
| `R01_papillary_intracavitary` | 0.0141 | 0.295 | 0.0079 | 0.0098 | 0.0980 |
| `R02_exterior_bright_interface` | 0.0141 | 0.313 | 0.0076 | 0.0133 | 0.0970 |
| `R03_regional_wall_motion` | 0.0221 | 0.522 | 0.0059 | 0.0147 | 0.1001 |
| `R04_center_motion_drift` | 0.0149 | 0.324 | 0.0066 | 0.0116 | 0.0959 |
| `R05_slice_migration` | 0.0122 | 0.263 | 0.0059 | 0.0100 | 0.0932 |
| `R06_localized_signal_loss` | 0.0153 | 0.360 | 0.0071 | 0.0110 | 0.1039 |
| `R07_spatial_gain_unclipped` | 0.0145 | 0.313 | 0.0053 | 0.0143 | 0.0766 |
| `R08_heavy_noise_blur` | 0.0183 | 0.362 | 0.0077 | 0.0196 | 0.1288 |
| `R09_motion_ghosts` | 0.0150 | 0.326 | 0.0044 | 0.0143 | 0.0937 |
| `R10_adversarial_proposals` | 0.0140 | 0.289 | 0.0060 | 0.0120 | 0.0923 |
| `R11_compound_stress` | 0.0327 | 0.734 | 0.0115 | 0.0249 | 0.1226 |
| **Regimes 0–10 Ceiling** | **0.0330** | **0.730** | **0.0110** | **0.0450** | **0.1730** |
| **Regime 11 Ceiling** | **0.0470** | **1.200** | **0.0140** | **0.0480** | **0.1600** |

---

## 5. Post-Freeze Oracle Review & Hygiene Confirmation

- Post-freeze inspection of `solution/adapter.inc` and `solution/bank.inc` confirms all three Round-0 defects were cleanly resolved using physically general variable projection with per-ray receive-field slope, free exterior slope, bidirectional epicardial contrast, asymmetric IRLS papillary occlusion rejection, and zero-frequency-free wall stiffness (no hardcoded phantom template or area conservation bias).
- Temporary verification Docker image `bmebench-b-bme-282-miccai-samed-2-selective-memory-en:verify` removed; zero orphaned containers remain; zero provenance leaks in `tasks/bme-282-miccai-samed-2-selective-memory-en/`.
