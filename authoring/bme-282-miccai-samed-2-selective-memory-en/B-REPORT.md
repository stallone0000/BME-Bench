# Role B Blind Independent Verification Report — `bme-282-miccai-samed-2-selective-memory-en`

**Verdict:** `needs_a_repair` (`harbor_oracle_reward = 0.0`, `harbor_nop_reward = 0.0`, `wrong_controls_failed = 4/4`)

---

## 1. Pre-Check Summary (Strict Blind Phase)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited **before** reading `solution/` or Role A's private files:

- **Day-1 Anonymity & Provenance Hygiene:** PASS. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across `instruction.md`, `task.toml`, `environment/**`, and our new `tests/**`. All 9 SHA-256 checksums matched `PUBLIC-HANDOFF.md`.
- **Container & Base Image:** PASS. `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64` with default root user and `PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity:** PASS. The task preserves the real upstream PyTorch `TemporalAdapter` (`adapter.py`) and selective memory bank operations `select_memory_by_similarity_and_iou` / `update_memory_bank` (`bank.py`) wired through the streaming one-frame-at-a-time inference path (`stream.py`).
- **Contract Clarity:** `CONTRACT.md` clearly specifies the polar grid (`48` circular angles, `48` radial mm with zero half-pixel offset), streaming clock (`33` frames, `50 ms`, `phase in [0, 1]` float32), bounded 8-slot / top-3 read memory bank, hard geometry constraints (`float64` on `float32` outputs, zero tolerance), and exact 5-metric scoring across 12 regimes (10 studies × 32 scored frames = 320 frames per regime).

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-282-miccai-samed-2-selective-memory-en/tests/`)

Designed and frozen **strictly from `CONTRACT.md`** before inspecting `solution/`:

- **Files:** `tests/test.sh`, `tests/verify.py`, `tests/phantom.py`, and pristine `tests/ref/{adapter.py,bank.py,stream.py}`.
- **Fresh Isolation & Zero-Lookahead Enforcement:** `verify.py` verifies exact byte-for-byte immutability of fixed source outside `# BEGIN EDIT` / `# END EDIT` in `/workspace/adapter.py` and `/workspace/bank.py`, copies ONLY those two files alongside pristine `tests/ref/stream.py` into a clean temp directory (`mktemp -d`), and streams frames **one frame at a time** over stdin/stdout (reading contour `t` before sending frame `t+1`).
- **Subpixel Phantom Fidelity:** `tests/phantom.py` renders continuous star-shaped mid-ventricular short-axis cardiac MR cine sequences on a 5× radially supersampled grid (`0.2 mm`) with symmetric Gaussian PSF, exact integer-mm sampling (verified subpixel boundary alignment `|zero_cross_dr| <= 0.05 mm` across R00 S0–S9), exact Rician magnitude noise (`>= 0`, unclipped), Cartesian phase-encode motion ghosts, smooth spatial gain fields, localized signal loss, heterogeneous exterior (dark lung + bright RV blood pool + outer RV free wall + secondary bright rim), intracavitary papillary muscles, regional wall thickening heterogeneity, residual center motion, slice migration, and correlated drifting/corrupted proposals.
- **8 Weighted Hidden Families (89 Total Cases):**
  1. `F0_integration_and_anti_bypass` (3 cases): fixed-source marker checks for `adapter.py`/`bank.py`, plus instrumented upstream PyTorch call-count probe (`TemporalAdapter.forward == 33`, `select_memory_by_similarity_and_iou == 32`, `update_memory_bank == 33`).
  2. `F1_purity_determinism_and_causality` (4 cases): zero-lookahead 1-frame pipe streaming, cross-study isolation bit-for-bit determinism (`Study A -> Study B -> Study A`), direct hook-level purity (`rank`, `decode`, `eviction` on `X -> Y -> X` in `torch.inference_mode()`), and workspace cleanliness + peak RSS `<= 3 GiB`.
  3. `F2_edge_cases_and_hard_geometry` (5 cases): `E0` exact `phase = 0.0 / 1.0` wraparound + fully swapped hints (`hint[0] > hint[1]`), `E1` extreme out-of-bounds jagged hints (`[-15, 85]` mm), `E2` extreme unclipped gain (`> 2.5`) & dim (`0.15`), `E3` near-boundary tight thin wall (`3.0 mm`), `E4` severe transient multi-frame darkout.
  4. `F3_clinical_regimes_anatomical` (24 cases): Regimes 0–3 (`R00_nominal_baseline`, `R01_papillary_intracavitary`, `R02_exterior_bright_interface`, `R03_regional_wall_motion`) — hard geometry + 5 metrics each.
  5. `F4_clinical_regimes_kinematic` (12 cases): Regimes 4–5 (`R04_center_motion_drift`, `R05_slice_migration`).
  6. `F5_clinical_regimes_acquisition` (24 cases): Regimes 6–9 (`R06_localized_signal_loss`, `R07_spatial_gain_unclipped`, `R08_heavy_noise_blur`, `R09_motion_ghosts`).
  7. `F6_clinical_regimes_proposals_and_compound` (12 cases): Regimes 10–11 (`R10_adversarial_proposals`, `R11_compound_stress`).
  8. `F7_pooled_quantitative_sla` (5 cases): Unweighted mean across all 12 regime means for all 5 contract metrics.

---

## 3. Independent Wrong-Control Matrix (`b-controls/`, Private)

All 4 independent wrong controls were executed against the frozen `/tests/test.sh` inside clean `--rm --cpus=2` containers (with 2-thread caps):

| Control | Description | Reward | Cases Passed | Families Failed | Pooled Metrics (`dice / tail / cav / wall / mot`) |
|---|---|---:|---:|---|---|
| `01_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 3 / 89 | F0–F7 (8/8) | No output (crashes cleanly on `t=1`) |
| `02_standalone_bypass` | Replaces `/workspace/stream.py`, drops `bypass_tracker.py`, tampers outside `# BEGIN EDIT` | **0.0** | 1 / 3 | F0 (early fail) | Blocked at fixed-source check (`0.00s`) |
| `03_decoupled_static` | Valid markers; hard-geometry projection + circular smoothing of `hint`, default bank | **0.0** | 24 / 89 | F3–F7 (5/8) | `0.1835 / 3.139 / 0.1604 / 0.1493 / 0.7185` (5/5 pooled fail) |
| `04_strong_competent_baseline` | Valid markers; recency/FIFO bank + classical parabolic subpixel radial gradient + EWMA + hint fusion + exact hard-geometry projection | **0.0** | 51 / 89 | F3–F7 (5/8) | `0.0793 / 1.996 / 0.0381 / 0.0964 / 0.3319` (5/5 pooled fail, 38/60 regime checks fail) |

Notice that `03_decoupled_static` and `04_strong_competent_baseline` cleanly pass `F0` (3/3), `F1` (4/4), and `F2` (5/5, peak RSS `541.6 MiB <= 3072 MiB`), and fail specifically on the quantitative clinical/acquisition/proposal regimes and pooled SLAs.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via the exact Harbor 0.28.0 commands (`harbor run -e docker -a oracle` and `-a nop`):

| Run | Harbor Reward | Exceptions | Total Runtime | Verifier Elapsed | Peak RSS | Cases Passed |
|---|---:|---:|---:|---:|---:|---:|
| `harbor ... -a oracle` | **0.0** | 0 | 64 s | 46.08 s (`13.0×` below 600s timeout) | 561.6 MiB | **72 / 89** (`F0`: 3/3, `F1`: 4/4, `F2`: 5/5; 17 quantitative failures) |
| `harbor ... -a nop` | **0.0** | 0 | 31 s | ~14 s | ~330 MiB | **3 / 89** |

### Exact Oracle vs Strong-Baseline vs De-Overfitted Diagnostic vs Ceiling Table

| Metric | Contract Pooled Ceiling | `04_strong_competent_baseline` | Role A `oracle` (Harbor) | Oracle Headroom | De-overfitted Diagnostic* | Diagnostic Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `wall_dice` | `0.0760` | `0.0793` (FAIL) | **`0.0624`** (PASS) | `+17.9%` | `0.0237` (PASS) | `+68.8%` |
| `tail_mm` | `1.3600` | `1.9955` (FAIL) | **`1.3997`** (FAIL) | **`-2.9%`** | `0.5607` (PASS) | `+58.8%` |
| `cavity_area` | `0.0153` | `0.0381` (FAIL) | **`0.0245`** (FAIL) | **`-60.4%`** | `0.0110` (PASS) | `+28.1%` |
| `wall_area` | `0.0610` | `0.0964` (FAIL) | **`0.0675`** (FAIL) | **`-10.7%`** | `0.0252` (PASS) | `+58.7%` |
| `motion_mm` | `0.2970` | `0.3319` (FAIL) | **`0.1237`** (PASS) | `+58.4%` | `0.1183` (PASS) | `+60.2%` |

*\*De-overfitted Diagnostic = Role A's own `solution/bank.inc` + `solution/adapter.inc` with ONLY the three hardcoded phantom assumptions in `fit_profile` / outer-peak polarity removed (linear radial gain basis `r_lin` added to `U`, bidirectional `|edge|` / unconstrained `v[2]` exterior contrast, localized outer window instead of hardcoded `dy - 4.6` / `template`, and mean-centered `wall - mean(wall)`).*

### Role A Oracle Per-Regime Failures (14 Regime Checks + 3 Pooled Checks = 17 Failures)

| Regime | `wall_dice` | `tail_mm` | `cavity_area` | `wall_area` | `motion_mm` | Failed Checks |
|---|---:|---:|---:|---:|---:|---|
| `R00_nominal_baseline` | 0.0619 | 1.259 | **0.0301** (>0.023) | 0.0607 | 0.1169 | `cavity_area` |
| `R01_papillary_intracavitary` | 0.0559 | 1.313 | 0.0157 | 0.0454 | 0.1205 | none |
| `R02_exterior_bright_interface` | 0.0662 | **1.574** (>1.55) | **0.0251** (>0.023) | **0.0877** (>0.077) | 0.1145 | `tail_mm`, `cavity_area`, `wall_area` |
| `R03_regional_wall_motion` | 0.0609 | 1.271 | 0.0217 | 0.0673 | 0.1174 | none |
| `R04_center_motion_drift` | 0.0541 | 1.299 | **0.0234** (>0.023) | 0.0616 | 0.1118 | `cavity_area` |
| `R05_slice_migration` | 0.0707 | 1.404 | **0.0274** (>0.023) | **0.0813** (>0.077) | 0.1197 | `cavity_area`, `wall_area` |
| `R06_localized_signal_loss` | 0.0594 | 1.358 | 0.0195 | 0.0493 | 0.1325 | none |
| `R07_spatial_gain_unclipped` | 0.0591 | 1.266 | **0.0329** (>0.023) | 0.0494 | 0.1078 | `cavity_area` |
| `R08_heavy_noise_blur` | 0.0687 | **1.585** (>1.55) | **0.0297** (>0.023) | **0.0976** (>0.077) | 0.1621 | `tail_mm`, `cavity_area`, `wall_area` |
| `R09_motion_ghosts` | 0.0667 | 1.487 | **0.0340** (>0.023) | 0.0764 | 0.1302 | `cavity_area` |
| `R10_adversarial_proposals` | 0.0499 | 1.213 | 0.0171 | 0.0513 | 0.1074 | none |
| `R11_compound_stress` | 0.0752 | **1.766** (>1.74) | 0.0178 | **0.0818** (>0.080) | 0.1432 | `tail_mm`, `wall_area` |

---

## 5. Exact Root-Cause Diagnosis & Reproducible Counterexamples (for 1-Pass Role A Repair)

Post-blind inspection of `solution/adapter.inc` reveals **three specific hardcoded assumptions overfit to Role A's private synthetic generator** that directly contradict `CONTRACT.md`:

1. **No radial spatial-gain basis in `fit_profile()` (`solution/adapter.inc` lines 90–102):**
   - `CONTRACT.md` explicitly states: *"Expect ... spatial gain changes ... Image intensity is nonnegative in arbitrary units, typically around 0 to 1, with no clipping at 1."*
   - `fit_profile()` models each ray as piecewise constant across the entire cavity (`U = [1, ndtr(-dx), ndtr(dy), ndtr(dy - 4.6)]`). Under a smooth radial coil-sensitivity gradient (e.g., **reproducible counterexample `R00 S4`**, where the image's exact 50% boundary zero-crossing is verified at `zero_cross_dr = +0.046 mm`, and `b_in = 0.82` rises gently to `b_near = 0.88`), the constant-cavity model underestimates boundary blood intensity and pushes the endocardium outward by **`mean_da = +0.539 mm`** (`t=1: +0.621 mm`), blowing `cavity_area` to **`0.0581`** (nearly 4× the pooled ceiling!). Adding a regularized linear radial slope basis (with robust IRLS downweighting of papillary dark lobes so `R01` stays below `0.023`) eliminates this bias (`cavity_area: 0.0245 -> 0.0110`).
2. **Hardcoded positive-only epicardial contrast & hardcoded synthetic template (`solution/adapter.inc` lines 66, 90–96):**
   - `CONTRACT.md` states: *"The exterior can be heterogeneous and another bright interface may be visible."*
   - Line 66 calls `peaks(edge, outer, .014, 1.9)`, which ONLY detects **positive** radial gradients (`I_ext > I_myo`), ignoring dark-lung sectors (`I_lung < I_myo`).
   - Lines 90–95 hardcode `template = np.array([.245, .43, .25, .14])` with `penalty = np.diag([2., 1., 1., 4.])` and `ndtr(dy - 4.6)` at fixed PSF `1.08` (hardcoding a bright exterior step `+0.25` and a secondary bright interface at **exactly `4.6 × 1.08 = 4.97 mm`** outside `b`).
   - **Reproducible counterexamples `R00 S2`, `R00 S7`, `R00 S9` (and `R02`):** When a bright RV blood pool (`0.74–0.92`) abuts the septum and transitions to a dark RV free wall (`0.14–0.24`) at `b + 6..10 mm`, `ndtr(dy - 4.6)` pulls `b` inward by **`mean_db = -0.756 mm` (`S2`), `-0.444 mm` (`S7`), `-0.712 mm` (`S9`)**, blowing `wall_area` to `0.1045–0.1275` and `tail_mm` to `1.61–1.86 mm`. Using bidirectional exterior contrast (`|edge|` or sign-adaptive `v[2]` without a positive-only ridge template) and localizing the fit window around the wall resolves this completely (`wall_area: 0.0675 -> 0.0252`, `tail_mm: 1.400 -> 0.561`).
3. **Rigid wall-area conservation coupling (`mass = r1^2 - r0^2`, `solution/adapter.inc` lines 59, 63, 73, 111–116):**
   - `CONTRACT.md` explicitly states: *"No particular error distribution or conserved area is guaranteed."*
   - When 2D cross-sectional myocardial area changes by a realistic `+10%` between ED and ES (systolic thickening / longitudinal shortening), penalizing `wall = b - np.sqrt(a*a + mass)` directly couples `a` and `b`, biasing `a` outward and `b` inward. Centering `wall_dev = wall - np.mean(wall)` (or relaxing the mean area constraint while preserving angular thickness smoothness) eliminates this bias while retaining full structural regularization.

### Recommended 1-Pass Fix for Role A
Update `solution/adapter.inc` (keeping `solution/bank.inc`, `CONTRACT.md`, and `environment/**` clean and general) to:
1. Handle smooth radial spatial gain variation inside the cavity/exterior in `fit_profile()` while keeping Huber/IRLS outlier rejection strong against intracavitary papillary dark tissue (`R01`),
2. Support heterogeneous exterior contrast polarity (both dark lung `ext < myo` and bright RV/fat `ext > myo`, with outer free wall / secondary bright interfaces at arbitrary radial distances instead of hardcoded `template = [.245, .43, .25, .14]` and `dy - 4.6`),
3. Decouple mean 2D wall-area change from `mass = r1^2 - r0^2` so non-conserved wall area does not bias cavity radius,
4. Re-verify on both Role A's dev/fresh suites and Role B's independent hidden verifier (`tests/test.sh`).
