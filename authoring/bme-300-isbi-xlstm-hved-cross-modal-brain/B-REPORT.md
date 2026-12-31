# Role B Blind Independent Verification Report — `bme-300-isbi-xlstm-hved-cross-modal-brain`

**Verdict:** `needs_a_repair`

---

## 1. Strict Blind Pre-Check & Authenticity Audit

All public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited strictly prior to reading `solution/` or `A-REPORT.md`.

- **Day-1 Anonymity & Zero Provenance Leaks:** PASS. Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in any public file.
- **Dockerfile & Base Image:** PASS. `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, and copies only `*.py` and `CONTRACT.md`.
- **Real-BME-Systems Authenticity:** PASS. The task genuinely exercises the extracted upstream xLSTM-HVED operators (`GaussianBank.forward` Product-of-Experts fusion in `fusion.py`, `memory.retrieve` bidirectional 3D mLSTM scan in `memory.py`, and `PairedGate.forward` dual-branch scSE/csSE gating in `branches.py`) wired through `engine.infer`. It is not a toy stdin/stdout puzzle or trivial sklearn/PyTorch fit.
- **Contract Consistency & Hidden-Trap Audit:** **FAIL (`needs_a_repair`)** — detailed in Section 5 below.

---

## 2. Independent Blind Hidden Verifier Architecture

Built strictly from `environment/CONTRACT.md` without reading `solution/` or Role A's draft tests, and installed in `tasks/bme-300-isbi-xlstm-hved-cross-modal-brain/tests/`:

- `test.sh`: Harbor 0.28.0 main-container entrypoint (`trap cleanup EXIT`, 2-thread CPU caps, 560s timeout guard inside 600s verifier budget, crash-safe `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- `phantom_gen.py`: Deterministic synthetic 3D postoperative brain MRI generator (`28x28x28`, 1 mm isotropic, `(z, y, x)` order) faithfully implementing every physical and geometric specification in `CONTRACT.md`:
  - All 15 nonempty modality subsets with exact exam counts (`80` T1ce-only, `24` each T1/FLAIR/T2-only, `10` each for the 11 multi-sequence regimes = `262` exams total).
  - Realistic normal parenchyma `atlas` with folded GM/WM interfaces and correlated 3D texture.
  - Irregular, non-concentric single dominant lesion (center offset `<= 2.8 mm` per axis, WT diameter `15.0–21.2 mm`, TC diameter `9.2–13.8 mm`, patchy irregular enhancing rim, postoperative fluid resection cavity interrupting the rim, all 3 tumor regions nonempty).
  - Site-jittered clinical `signature` around `smoke.py` values + smoothly correlated biological variability (`std ~ 0.008–0.015`, yielding irreducible completion RMSE floor `0.00718` and gradient RMSE floor `0.00173`, well below ceilings `0.031` and `0.0235`).
  - Exact separable isotropic Gaussian PSF (`r = floor(4*psf + 0.5)`, normalized per axis, half-sample symmetric reflection `mode='reflect'`, `psf in [0.55, 0.88]` mm).
  - Observed-scan-only corruptions: sequence-dependent smooth degree-2 3D multiplicative receive fields (`B_m = exp(poly2)`), wrapped `y`-axis phase-encode ghosts (Nyquist `N/2` and periodic motion ghosts, 3.5%–14% amplitude), and spatially varying Rician magnitude noise (`noise in [0.016, 0.036]`, smooth g-factor modulation).
- `worker_runner.py` & `verifier.py`: Isolated fresh subprocess execution, SHA-256 frozen file checks (`engine.py`, `memory.py`), prefix byte-identity through `# Extension` + canonical AST skeleton & docstring-stripped body-change checks (`fusion.py`, `branches.py`), `sys.setprofile` runtime anti-bypass execution proof (`GaussianBank.calibrate/forward`, `engine.spatial`, `memory.retrieve`, `PairedGate.decode/forward`), post-run anti-monkeypatch check, input immutability, in-process reversed-order & cross-process determinism, CPU-only & `<= 3 GiB` RSS check, stdout cleanliness, `12x12x12` smoke-size check, and exact float64 metric evaluation across 8 weighted families (`F01`–`F08`, `120` mandatory checks).

---

## 3. Independent Wrong-Control Discrimination Matrix

Four independent wrong controls (stored privately in `authoring/bme-300-isbi-xlstm-hved-cross-modal-brain/b-controls/`) were evaluated against the blind verifier inside `bmebench-b-bme-300-isbi-xlstm-hved-cross-modal-brain:verify` (`--cpus=2`, 2-thread caps):

| Control | Description | Reward | Checks Passed | F01 Integrity | Pooled WT (`<=0.0336`) | Pooled TC (`<=0.0835`) | Pooled ET (`<=0.1220`) | Pooled Comp (`<=0.0310`) | Pooled Grad (`<=0.0235`) | Worst Regime Exceeding Caps |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---|
| 1. `nop` | Untouched starter workspace | `0.0` | `18 / 120` | FAIL (AST bodies unchanged) | `0.4000` | `0.7031` | `0.7009` | `0.1137` | `0.0696` | All 15 regimes (`F01..F08` fail) |
| 2. `ctrl2_bypass` | Valid static hashes/AST; runtime monkey-patches `engine.spatial` | `0.0` | `18 / 120` | FAIL (`antibypass_upstream_execution`, `no_runtime_monkeypatch`) | `0.3671` | `0.7058` | `0.6433` | `0.1183` | `0.0761` | All 15 regimes (`F01..F08` fail) |
| 3. `ctrl3_naive` | Scalar median gain per sequence + static `local`/`context` blend | `0.0` | `23 / 120` | PASS (`19/19`) | `0.2930` | `0.6170` | `0.5539` | `0.0987` | `0.0531` | All 15 regimes (`F02..F08` fail) |
| 4. `ctrl4_strong` | Bug-free classical baseline: 10-term deg-2 IRLS bias + Rician debiasing + local `sd` + 5-iter 3D Potts MRF + PSF forward blur + `PairedGate` pre-comp (no y-ghost removal / no joint PV deconvolution) | `0.0` | `61 / 120` | PASS (`19/19`) | `0.0867` | `0.3939` | `0.3833` | `0.0720` | `0.0294` | `F02..F08` fail (5/5 pooled axes fail) |

All 4 independent wrong controls cleanly fail (`reward = 0.0`) with zero crashes and peak RSS `~974–983 MiB`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

Ran native `harbor run -e docker` on `/data/shared/benchmarks/bme-bench/tasks/bme-300-isbi-xlstm-hved-cross-modal-brain`:

- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `18 / 120` checks passed, verifier wall `45.64s`, peak RSS `974.07 MiB`.
- **Harbor `oracle`**: **`reward = 0.0`** (**FAILED!**), `0` exceptions, `82 / 120` checks passed, verifier wall `117.97s`, peak RSS `984.92 MiB`.
  - `F01_integrity_and_antibypass`: **PASS (`19/19`)** — all static hashes, AST checks, anti-bypass `setprofile` execution proof, determinism, memory (`985 MiB <= 3072 MiB`), CPU-only, and timing checks passed.
  - `F02..F08`: **FAIL** — 20/262 exams failed per-exam clinical safety (`FP0 > 0.02`, worst `FP0 = 0.0620` on `R01_T1ce_only`), and 4/5 pooled + 5/5 worst-regime SLA ceilings failed!

### Oracle vs Strong Baseline vs Irreducible Floor vs `CONTRACT.md` Ceilings (Full 262-Exam Blind Suite)

| Metric | Irreducible Floor (True Label + True PSF) | `CONTRACT.md` Ceiling | Harbor `oracle` | Oracle Headroom | `ctrl4_strong` Baseline | Oracle Status |
|---|---:|---:|---:|---:|---:|:---:|
| Pooled WT Dice loss | `0.00000` | `0.03360` | **`0.04946`** | `-47.2%` | `0.08666` | **FAIL** |
| Pooled TC Dice loss | `0.00000` | `0.08350` | **`0.15501`** | `-85.6%` | `0.39394` | **FAIL** |
| Pooled ET Dice loss | `0.00000` | `0.12200` | **`0.18407`** | `-50.9%` | `0.38329` | **FAIL** |
| Pooled Completion RMSE | `0.00718` | `0.03100` | **`0.04163`** | `-34.3%` | `0.07200` | **FAIL** |
| Pooled Gradient RMSE | `0.00173` | `0.02350` | `0.02305` | `+1.9%` | `0.02935` | PASS (only 1.9% margin) |
| Worst-regime WT Dice loss | `0.00000` | `0.08900` | **`0.10765`** (`R01_T1ce_only`) | `-21.0%` | `0.31273` | **FAIL** |
| Worst-regime TC Dice loss | `0.00000` | `0.12650` | **`0.29076`** (`R04_T2_only`) | `-129.8%` | `0.64818` | **FAIL** |
| Worst-regime ET Dice loss | `0.00000` | `0.25100` | **`0.39189`** (`R03_FLAIR_only`) | `-56.1%` | `0.86398` | **FAIL** |
| Worst-regime Completion RMSE | `0.01180` | `0.04690` | **`0.06425`** (`R02_T1_only`) | `-37.0%` | `0.12040` | **FAIL** |
| Worst-regime Gradient RMSE | `0.00273` | `0.02880` | **`0.03219`** (`R02_T1_only`) | `-11.8%` | `0.04382` | **FAIL** |

---

## 5. Root-Cause Factor Decomposition & Exact Defects for Role A

After freezing `tests/` and observing Harbor `oracle = 0.0`, we audited `solution/` (`calibration.py`, `tissue.py`, `sweep.c`) and ran a controlled 4-condition ablation (45 exams, 3 per regime across all 15 regimes) to isolate EVERY hidden assumption in Role A's reference solution:

| Ablation Condition (Oracle, 15 Regimes) | Pooled WT (`<=0.0336`) | Pooled TC (`<=0.0835`) | Pooled ET (`<=0.1220`) | Pooled Comp (`<=0.0310`) | Pooled Grad (`<=0.0235`) | Worst TC (`<=0.1265`) | Worst ET (`<=0.2510`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `full_blind` (100% `CONTRACT.md`-compliant: y-wrap ghosts + deg-2 bias + non-concentric rim-interrupting cavity) | `0.0435` | `0.1509` | `0.1889` | `0.0394` | `0.0225` | `0.2914` | `0.4532` |
| 2. `no_ghost` (remove y-wrap ghosts only) | `0.0356` | `0.1337` | `0.1738` | `0.0374` | `0.0218` | `0.3003` | `0.6076` |
| 3. `no_ghost + harm_bias` (also drop $r^2$ from smooth receive field) | `0.0257` | `0.0934` | `0.1126` | `0.0295` | `0.0190` | `0.2803` | `0.3923` |
| 4. `concentric + harm_bias + no_ghost` (concentric shells matching `tissue.py`'s `0.255/0.46/0.665/0.98` + central cavity) | **`0.0101`** | **`0.0235`** | **`0.0344`** | **`0.0174`** | **`0.0154`** | **`0.0868`** | **`0.1237`** |

This proves **four concrete defects** that Role A should fix in ONE pass:

1. **`ORACLE_HARDCODES_CONCENTRIC_GEOMETRY_CONTRADICTING_CONTRACT`**:
   - `CONTRACT.md` explicitly states: *"Typical whole-lesion diameters are 14–22 mm, with a roughly 9–14 mm core. Boundaries are irregular, orientation and shape vary, and compartments need not be concentric or connected. Enhancement can be patchy around a necrotic region. A fluid cavity can interrupt the rim."*
   - Yet `solution/tissue.py` (lines 53–61) hardcodes rigid concentric radial shell priors: `extent = np.clip(..., 7.7, 9.2)` (clamping diameter to `15.4–18.4 mm`), label 4 (cavity) restricted to the dead center `depth < 0.255` with a `-10 * max(0, depth - 0.81)` penalty, label 1 (core) to `depth < 0.46`, label 3 (ET) to `0.435 < depth < 0.665`, and label 2 (edema) to `depth > 0.66` with steep sigmoid slopes (`15..22`).
   - Whenever a postoperative fluid cavity interrupts the enhancing rim (as `CONTRACT.md` explicitly describes), `tissue.py` suppresses cavity by ~`-9` to `-12` log-odds on the rim and collapses TC/ET accuracy (`Worst TC = 0.2803` vs `0.1265`, `Worst ET = 0.3923` vs `0.2510` even with zero ghosts and harmonic-only bias). Switching from non-concentric rim-interrupting cavity to concentric central cavity drops oracle Pooled TC error by **74.8%** (`0.0934 -> 0.0235`) and Pooled ET error by **69.4%** (`0.1126 -> 0.0344`).
2. **`ORACLE_MISSING_Y_GHOST_SUPPRESSION`**:
   - `CONTRACT.md` states: *"phase-encode ghosts corrupt the observed examination only. Ghosts can wrap along y. The target has no wrap."*
   - `solution/calibration.py` implements **zero** wrapped `y`-axis phase-encode ghost detection or suppression. Under realistic 4%–14% `y`-wrapped ghosts, `oracle`'s `R01_T1ce_only` normal-parenchyma FP rises to `0.0620` (failing `<= 0.02` in 14/80 exams) and `WT Dice loss` rises to `0.1076` (failing `<= 0.089`).
3. **`UNDOCUMENTED_HARMONIC_BIAS_ASSUMPTION`**:
   - `CONTRACT.md` states only *"Sequence-dependent smooth multiplicative receive fields"*, which in real MRI ($B_1^-$ receive coils) includes isotropic radial falloff ($r^2 = x^2 + y^2 + z^2$).
   - `solution/calibration.py` (line 12) fits only the 9 harmonic polynomials `[1, x, y, z, xy, yz, zx, x^2-y^2, y^2-z^2]` and omits $r^2$. Dropping $r^2$ alone cut oracle errors by 21%–35% (`WT: 0.0356 -> 0.0257`, `TC: 0.1337 -> 0.0934`, `ET: 0.1738 -> 0.1126`, `Comp: 0.0374 -> 0.0295`).
4. **`CONTRACT_CEILINGS_OVERFITTED_AND_LOW_HEADROOM`**:
   - Even in Role A's own `A-REPORT.md` final blind seed (`4729061`), `worst TC` headroom was only **9.58%** (`0.11439` vs `0.1265` ceiling) — below the mandatory `>= 15%` fair oracle headroom bar.
   - Under true `CONTRACT.md` non-concentric lesions with rim-interrupting cavities, full degree-2 smooth receive fields, and realistic `y`-wrapped ghosts, the current single-sequence ceilings (`worst TC <= 0.1265`, `worst ET <= 0.251`) cannot be met fairly without hardcoding Role A's secret concentric shell radii (`0.255 / 0.435 / 0.46 / 0.665`).

---

## 6. Actionable Single-Pass Repair Plan for Role A & Reproducible Counterexample

To resolve all four defects cleanly in one pass:

1. **Upgrade `solution/calibration.py`**:
   - Fit a full 10-term degree-2 3D smooth receive field (including $r^2$, anchored robustly on peripheral normal parenchyma) rather than assuming harmonic-only fields.
   - Add genuine wrapped `y`-axis phase-encode ghost detection and inversion (e.g., circular correlation / 1D FFT deconvolution along `y` using background parenchyma residuals against `atlas`).
   - Use exact Rician quadrature debiasing (`s^2 - 2*sigma^2`, or document if half-variance).
2. **Upgrade `solution/tissue.py`**:
   - Remove hardcoded concentric radial thresholds (`depth < 0.255` for cavity, `0.435 < depth < 0.665` for ET, `extent in [7.7, 9.2]`).
   - Replace with a geometry-agnostic data-driven + anatomical-adjacency prior that allows fluid cavities anywhere around/interrupting the rim, irregular non-concentric compartments, and the full `14–22 mm` diameter range stated in `CONTRACT.md`.
3. **Recalibrate `CONTRACT.md` ceilings**:
   - Set pooled and worst-regime ceilings against the upgraded non-concentric + full-bias + wrapped-ghost problem with **`>= 15%`–`24%` headroom on ALL 10 continuous axes** (including independent blind holdout seeds), while confirming `strong_competent_baseline` still fails `0.0` on `>= 2` axes/families.

### Reproducible Counterexample Command
The blind verifier is installed in `/data/shared/benchmarks/bme-bench/tasks/bme-300-isbi-xlstm-hved-cross-modal-brain/tests/`. To reproduce Harbor `oracle = 0.0` directly:
```bash
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  harbor run -e docker -p /data/shared/benchmarks/bme-bench/tasks/bme-300-isbi-xlstm-hved-cross-modal-brain \
  -a oracle --jobs-dir /data/shared/benchmarks/bme-bench/synth/b-verify-jobs --job-name bme-300-repro
```
