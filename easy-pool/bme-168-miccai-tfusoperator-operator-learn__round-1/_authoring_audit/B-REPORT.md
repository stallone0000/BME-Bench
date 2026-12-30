# Role B Blind Independent Verifier Report (Round 1)

- **Task ID**: `bme-168-miccai-tfusoperator-operator-learn`
- **Theme / Stack**: `T10_TDST` / `physics-robotics` (ARM64 CPU, `bmebench-base-physics-robotics:arm64`)
- **Status**: `ready_for_c`
- **Blind Independence**: The complete hidden verifier ([test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-168-miccai-tfusoperator-operator-learn/tests/test.sh) and [verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-168-miccai-tfusoperator-operator-learn/tests/verify.py)) was designed, calibrated, and frozen strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` or private Role A artifacts.

---

## 0. Pre-Check & Real-BME-Systems Authenticity Audit
- **Day-1 Anonymity & Provenance Scan**: Verified zero paper title/author/venue/DOI/arXiv/GitHub URLs and zero local paths/usernames/hostnames in `instruction.md`, `task.toml`, and `environment/**` (including `bank.f32` string scan). All 15 SHA256 digests match `PUBLIC-HANDOFF.md`.
- **Container Configuration**: `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded numerical env vars (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), and copies the workspace cleanly.
- **Authenticity**: Genuine transcranial focused ultrasound (tFUS) phased-array neural-operator systems task extending the upstream `FieldModel` (`DualEncoder`, `ConditioningModule`, `LatentProcessor`, `Decoder`) with frozen `bank.f32` weights (`93,980` params), multi-band (250/400/500 kHz) magnitude-only commissioning, online viscoelastic coupling-pad state-space tracking (`z_e, c_e`, discrete `shocks`, coupling `H`), lagging/slipped/drifted/impulse-corrupted envelope monitor scans, and causal cumulative acoustic exposure maps.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and physically self-consistent across all 42 quantitative ceilings and execution invariants.

---

## 1. Independent Hidden Verifier Architecture (`72` Mandatory Cases across `9` Families)
- **Isolated Reference Execution**: The root verifier constructs a clean reference `FieldModel` in a `0700` temporary directory strictly from verified immutable files and extension-point prefixes (never executing candidate code as root).
- **Worker Isolation & Causal Streaming**: Candidate code executes solely inside a `uid=65534, gid=65534` single-process subprocess (`python3 /workspace/run.py`, `OMP/OPENBLAS/MKL=1`, `CUDA_VISIBLE_DEVICES=""`). Each of the `432` hidden phantoms (`6 regimes × 72 sessions`, interleaved in a deterministic permutation with no regime IDs) streams epochs `0..8` strictly causally: epoch `e` is only transmitted after epoch `e-1` is received, validated, and scored.
- **Hidden Families (`9` distinct families, `72` total cases)**:
  1. `workspace_integrity` (`15` cases): Exact SHA256 of all 10 immutable supplied files, exact `# Extension point\n` prefix preservation and `<= 4,000,000` byte cap on `models/encoder.py`, `models/model.py`, `models/decoder.py`, zero external symlinks, world-readable/traversable permissions.
  2. `interface_and_physics_invariants` (`10` cases): Worker completion across all `432 × 9 = 3,888` epochs; `DualEncoder.frames` max abs error `<= 2e-6`; `Decoder.carriers` max complex error `<= 3e-6` MPa; finite outputs; `|mean(D)| <= 1e-7`; `D in [-7, 7]`; `A in [-1.5, 0.95]`; `Decoder.compound` synthesis consistency `<= 5e-6` MPa; pressures in `[0, 2]` MPa with positive peaks; `|max(p)/max(T) - 1| <= 0.12` across all `46,656` volumes.
  3. `regime_oblique` (`6` cases): `72` oblique-incidence tilted skull domes with thick-bone gradients and stronger coupling perturbations (`N=20`).
  4. `regime_split` (`6` cases): `72` two-hemisphere split arrays with bimodal delay spans approaching `6.7 us` and split-mode coupling (`N=20`).
  5. `regime_shadow` (`6` cases): `72` phantoms with 4 heavily attenuated dense-bone shadowed skull sectors (`ct ~ 0.80–0.96`, `N=20`).
  6. `regime_late` (`6` cases): `72` phantoms with late-onset transition curves (`fraction[l]` delayed until the second half of the monitor scan, `N=20`).
  7. `regime_memory` (`6` cases): `72` phantoms with high viscoelastic persistence (`rho in [0.78, 0.88]`, `beta in [0.82, 0.90]`), dominant slow-state coupling `H[:, 8:]`, and high detector lag (`[0.52, 0.66]`, `N=20`).
  8. `regime_dropout` (`6` cases): `72` partial-aperture phantoms with zero-weight sector dropouts across pilots, bursts, monitors, and drives, and shorter `N=18` monitor scans.
  9. `pooled_and_runtime_replay` (`11` cases): `6` pooled metric ceilings; reverse-order 2-session replay in a fresh isolated `uid=65534` worker verifying byte-for-byte identical `(D, A, V)` across all 9 epochs; clean exit code `0` for primary and replay workers; strict single-process enforcement (`0` child processes); peak RSS `<= 3 GiB`; total processing time `<= 540 s`.

---

## 2. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

| Run | Harbor Reward | Exceptions | Total Job Time | Verifier Time (`elapsed_sec`) | Peak RSS | Max Children | Cases Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | 0 | 1m 40s | **78.455 s** (`7.65x` timeout headroom vs `600 s`) | 580.71 MiB (`<= 3072 MiB`) | 0 | **72 / 72** |
| `nop` | **0.0** | 0 | 23s | 2.334 s | — | 0 | **18 / 72** |

### Oracle Quantitative Metrics & Headroom Across All 42 Ceilings

| Regime | Commission (HR%) | Delay (HR%) | Transmission (HR%) | Field (HR%) | Half-max (HR%) | Exposure (HR%) |
|---|---:|---:|---:|---:|---:|---:|
| **Oblique** | 0.006284 / 0.00810 (+22.4%) | 0.011115 / 0.01360 (+18.3%) | 0.010064 / 0.01325 (+24.1%) | 0.018422 / 0.02490 (+26.0%) | 0.019308 / 0.02690 (+28.2%) | 0.004736 / 0.00925 (+48.8%) |
| **Split** | 0.005976 / 0.00800 (+25.3%) | 0.010695 / 0.01340 (+20.2%) | 0.009332 / 0.01240 (+24.7%) | 0.016400 / 0.02440 (+32.8%) | 0.014556 / 0.02650 (+45.1%) | 0.004168 / 0.00865 (+51.8%) |
| **Shadow** | 0.006779 / 0.00860 (+21.2%) | 0.009111 / 0.01210 (+24.7%) | 0.009188 / 0.01250 (+26.5%) | 0.014802 / 0.02250 (+34.2%) | 0.015574 / 0.02400 (+35.1%) | 0.004035 / 0.00805 (+49.9%) |
| **Late** | 0.006032 / 0.00810 (+25.5%) | 0.009454 / 0.01330 (+28.9%) | 0.008860 / 0.01260 (+29.7%) | 0.015638 / 0.02430 (+35.6%) | 0.016189 / 0.02640 (+38.7%) | 0.004177 / 0.00850 (+50.9%) |
| **Memory** | 0.006063 / 0.00810 (+25.2%) | 0.008418 / 0.01310 (+35.7%) | 0.008348 / 0.01190 (+29.8%) | 0.014079 / 0.02380 (+40.8%) | 0.014680 / 0.02620 (+44.0%) | 0.004083 / 0.00840 (+51.4%) |
| **Dropout** | 0.006386 / 0.00860 (+25.8%) | 0.009637 / 0.01310 (+26.4%) | 0.009399 / 0.01300 (+27.7%) | 0.016015 / 0.02420 (+33.8%) | 0.017175 / 0.02610 (+34.2%) | 0.004306 / 0.00895 (+51.9%) |
| **Pooled** | **0.006253 / 0.00810 (+22.8%)** | **0.009738 / 0.01290 (+24.5%)** | **0.009198 / 0.01240 (+25.8%)** | **0.015893 / 0.02360 (+32.7%)** | **0.016247 / 0.02560 (+36.5%)** | **0.004251 / 0.00850 (+50.0%)** |

- **Minimum oracle headroom across all 42 ceilings**: **+18.27%** (`regime_oblique.delay`), with binding continuous pooled headrooms in the `22.8%–25.8%` range.
- **Worst-case volume peak relative error**: `0.05673 <= 0.12` across all `46,656` volumes.
- **Reverse-order fresh-worker replay**: Byte-for-byte identical across all 9 epochs of both replayed sessions.

---

## 3. Mandatory Independent Wrong-Control Discrimination Matrix (`5` Controls, All Fail `0.0`)

All private control scripts live under `authoring/bme-168-miccai-tfusoperator-operator-learn/b-controls/r1_controls/`.

| Control | Strategy Description | Reward | Cases Passed | Pooled Commission | Pooled Delay | Pooled Trans | Pooled Field | Pooled Half-max | Pooled Exposure | Key Failure Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Oracle** | Full coupled reference solution | **1.0** | **72 / 72** | 0.00625 | 0.00974 | 0.00920 | 0.01589 | 0.01625 | 0.00425 | None |
| **C1 (`nop`)** | Untouched starter workspace (Harbor `nop`) | **0.0** | 18 / 72 | — | — | — | — | — | — | All 8 non-integrity families (`NotImplementedError`) |
| **C2 (`bypass`)** | Preserves immutable hashes, bypasses frozen `raw` via analytic `ff * exp(-ct)` in `carriers` | **0.0** | 18 / 72 | — | — | — | — | — | — | Caught on session 0 by `invariants.carriers_max_err` (`1.30 s`) |
| **C3 (`r0_static`)** | **Archived Round-0 winning strategy**: bug-free full commissioning (`Commission=0.00620`, passes all 6 regimes!) + static `X_e = X_0` | **0.0** | 36 / 72 | **0.00620 (PASS)** | 0.18632 (FAIL) | 0.14798 (FAIL) | 0.26623 (FAIL) | 0.29276 (FAIL) | 0.08327 (FAIL) | All 6 regimes (`1/6` each), Pooled (`6/11`), peak rel err |
| **C4 (`strong_gaussian`)** | **Strong Competent Baseline**: bug-free full commissioning + exact `c_e`, `lag`, `fraction`, circular slip `h_b`, affine baseline, and 2-adjacent-impulse trimming, using continuous Gaussian MAP (omits discrete 9-hypothesis `shocks`) | **0.0** | 39 / 72 | **0.00620 (PASS)** | 0.03161 (FAIL) | 0.02593 (FAIL) | 0.04728 (FAIL) | 0.04980 (FAIL) | 0.00943 (FAIL) | Fails **all 6 regimes** (`1/6` or `2/6` each) & **5/6 Pooled metrics** (e.g., `Late Delay=0.06370`, `Dropout Delay=0.03805`, `Oblique Delay=0.02752`, `Memory Delay=0.01941`) |
| **C5 (`strong_nomem`)** | **Strong Shock-Aware Decoupled Baseline**: bug-free full commissioning + exact 9-hypothesis `shocks` + exact `lag`/slip/baseline/2-imp, ignoring slow memory `c_e` and transitional `fraction[l]` | **0.0** | 36 / 72 | **0.00620 (PASS)** | 0.10093 (FAIL) | 0.09897 (FAIL) | 0.15493 (FAIL) | 0.16586 (FAIL) | 0.03846 (FAIL) | Fails **all 6 regimes** (`1/6` each) & **5/6 Pooled metrics** |

---

## 4. Docker Hygiene & Final Checks
- Manual verification image `bmebench-b-bme-168-miccai-tfusoperator-operator-learn:verify` removed (`docker rmi -f`).
- Every manual `docker run` used `--rm`.
- `tasks/bme-168-miccai-tfusoperator-operator-learn/tests/` contains strictly `test.sh` and `verify.py` (no caches, temp files, or control artifacts).
