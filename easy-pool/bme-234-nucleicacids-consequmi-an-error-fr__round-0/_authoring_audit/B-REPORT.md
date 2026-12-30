# Role B Blind Independent Grader Report — `bme-234-nucleicacids-consequmi-an-error-fr`

## 1. Blind Pre-Check & Authenticity Audit

- **Strict Blind Independence**: Designed, implemented, and calibrated the complete hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/hidden_suite.py`, `tests/ref_lev.cpp`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `authoring/.../PUBLIC-HANDOFF.md`) without inspecting `solution/` or Role A private reports/drafts. Preserved only the Day-1-anonymous real human nanopore read tile dataset (`tests/tiles.npz`, verified clean zip headers with `1980-01-01` timestamps and empty comment) required by `CONTRACT.md` and the Oxford Nanopore Technologies PLC. Public License v2.0.
- **Day-1 Anonymity & Zero Provenance Leaks**: Full regex scan across `instruction.md`, `task.toml`, `environment/**` (excluding standard ONT `LICENSE`), and `tests/**` found zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, repository names, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and keeps the default root user required by Harbor Codex. `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream nanopore haploid consensus integration (`CountsFeatureEncoder._post_process_pileup` with `sym_indels=True` and `HaploidLabelScheme.decode_consensus` wired through immutable `pipeline.evaluate`), operating on real aligned human nanopore read windows (`tiles.npz`) with strand-aware support projection, exact global Levenshtein resampling-trajectory diagnostics, and coupled four-block combinatorial panel compression.
- **Contract Clarity**: `CONTRACT.md` is unambiguous across coordinate conventions, strand support weighting `2(f+r)+min(f,r)`, tie-breaking order (`*ACGT`), exact `Z` formulas (including gap-column confidence in `u, v`, population `ddof=0` std, `0.05` floor, and `w[i,j]` weighting on Block 2), standardized block RMSE aggregation, and inclusive pooled / per-regime limits.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | Role |
|---|---|
| `tests/test.sh` | Harbor main-container entry point (`chmod +x`), pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=2`), compiles `ref_lev.cpp` into a temporary directory cleaned up via `trap cleanup EXIT`, invokes `verify.py`, and enforces crash-safe `/logs/verifier/reward.txt` and `/logs/verifier/results.json`. |
| `tests/ref_lev.cpp` | Independent C++17 two-row Wagner-Fischer exact global Levenshtein distance kernel (self-checked against pure Python DP at startup). |
| `tests/hidden_suite.py` | Independent generator for all adversarial, invariant, boundary, and real nanopore workloads (all input arrays marked read-only `write=False`). |
| `tests/verify.py` | Independent reference implementation of strand-aware decoding, `Z` diagnostic computation, exactness checks (`tol = 1e-8`), independent scoring from verifier's own `Z`, peak RSS+VRAM memory monitoring (`< 3 GiB`), and JSON/reward reporting. |
| `tests/tiles.npz` | Preserved Day-1-anonymous real aligned human nanopore read windows across 10 distinct genomic intervals (`R = 22..48`, `M = 810..1215`, 800 major positions + up to 415 minor insertion columns). |

### Seven Weighted Mandatory Hidden Families (44 Cases Total)

1. **`contract_and_anti_bypass` (4 cases)**:
   - Exact SHA-256 verification of unmodified `/workspace/pipeline.py` (`9cdb7928...`).
   - Exact starter prefix SHA-256 preservation of `/workspace/features.py` (through `project` docstring) and `/workspace/labels.py` (through `compress` docstring).
   - Direct standalone invocation of `CountsFeatureEncoder().project(sample)` on read-only strand-bias and tie probes, plus stdout silence verification.
   - Direct standalone invocation of `HaploidLabelScheme().compress(...)` on synthetic probes specifically exposing gap-column confidence inclusion in `u, v`, population `ddof=0` std, `max(sigma, 0.05)` clamping, and `w[i,j]` vs `w[i,j+1]` on Block 2.
2. **`encoder_strand_and_tie_invariants` (3 cases)**:
   - Strand-balanced dominance (`3F+3R` support 15 beating `7F+0R` support 14) and exact support ties (`2F+2R` vs `5F+0R`).
   - Pairwise and 5-way symbol ties enforcing `* > A > C > G > T` first-maximum order.
   - Multi-minor insertions (`minor = 1, 2`), variable-minor under invariant-major families, and trailing insertions after the last major coordinate (`pos[-1, 1] > 0`).
3. **`boundary_and_degenerate_regimes` (6 cases)**:
   - Minimum supported size (`R=2, M=1, N=2, H=1, k=1`).
   - Empty full-bin consensus (`F == ""`) with mixed empty/non-empty sub-depth calls.
   - All-invariant window (`active.any() == False`, exercising `pipeline.py` fast path with `confidence = 1.0`).
   - Heavy duplicate/identical paths with distinct row IDs and boundary `k = N - 1`.
   - Boundary `k = 1` with single depth `H = 1` (`B == F`, Block 2 == Block 0).
   - Maximum supported size (`R=64, M=768, N=256, H=8, k=32`).
4. **`determinism_and_statelessness` (2 cases)**:
   - Interleaved statelessness (`Window A -> Window B -> Window A` bit-identical `gapped`, `confidence`, `Z`, and `sort(ids)`).
   - Fresh-subprocess 2-thread determinism check (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`).
5. **`nanopore_panel_exactness` (10 cases covering 200 windows)**:
   - Per-regime exactness verification across all 10 acquisition regimes × 20 windows = 200 windows: 0 symbol mismatches, `max_abs_err(confidence) <= 1e-8`, `max_abs_err(Z) <= 1e-8` across all `(N, 4, H, 2)` entries (including discarded paths), valid distinct integer `ids`, and stdout silence.
6. **`pooled_multi_objective_sla` (4 cases)**:
   - Pooled arithmetic mean of window block errors across all 200 nanopore windows against inclusive limits: Block 0 `<= 0.01155`, Block 1 `<= 0.01195`, Block 2 `<= 0.01315`, Block 3 `<= 0.01105`.
7. **`worst_regime_sla_and_resources` (15 cases)**:
   - All 10 individual regime 4-block checks + 4 worst-regime summary block checks against inclusive limits: Block 0 `<= 0.01340`, Block 1 `<= 0.01645`, Block 2 `<= 0.01645`, Block 3 `<= 0.01320`.
   - Peak combined memory `< 3072 MiB` (`3 GiB`).

### Ten Independent Nanopore Acquisition Regimes (`seed = 20261231`, 20 Windows Each)

| Regime | Tile | Strand Mode | Major Width | Depth Schedule | `(N, H, k)` |
|---|---|---|---|---|---|
| `R00_ins_heavy_balanced_geo` | `x0` | balanced | 220 | geometric | `(256, 8, 36)` |
| `R01_lowvar_fwd_skew_linear` | `x1` | fwd_skew | 320 | linear | `(256, 6, 38)` |
| `R02_deep_rev_skew_low` | `x2` | rev_skew | 300 | low-dense | `(256, 6, 40)` |
| `R03_modvar_balanced_high` | `x3` | balanced | 340 | high-tail | `(256, 7, 38)` |
| `R04_highvar_natural_low` | `x5` | natural | 280 | low-dense | `(256, 5, 42)` |
| `R05_highvar_fwd_skew_linear` | `x6` | natural (17F/8R) | 300 | linear | `(256, 5, 44)` |
| `R06_indel_natural_geo` | `x7` | natural (17F/8R) | 260 | geometric | `(256, 5, 40)` |
| `R07_deepest_rev_heavy_high` | `x13` | rev_heavy | 360 | high-tail | `(256, 7, 40)` |
| `R08_ins_rich_balanced_geo` | `x14` | balanced | 320 | geometric | `(256, 6, 40)` |
| `R09_mixed_extreme_skew_lin` | `x15` | extreme (18R/2F) | 300 | linear | `(256, 8, 36)` |

---

## 3. Wrong-Control Discrimination Matrix (`b-controls/`)

All five independent wrong controls were executed privately inside `bmebench-b-bme-234-nucleicacids-consequmi-an-error-fr:verify` (`--rm --cpus=2`, 2-thread env vars) against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Pooled `[B0, B1, B2, B3]` | Worst-Regime `[B0, B1, B2, B3]` | Failure Mode |
|---|---|---:|---:|---|---|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `3 / 44` | `inf, inf, inf, inf` | `inf, inf, inf, inf` | `NotImplementedError` across all evaluation families |
| `ctrl2_bypass` | Replaces `pipeline.py` directly, leaves encoder/decoder stubs | `0.0` | `4 / 44` | `inf, inf, inf, inf` | `inf, inf, inf, inf` | Caught by `contract_and_anti_bypass` (`1/4`) + all exactness families |
| `ctrl3_decoupled` | Exact encoder + exact C++ `Z`; optimizes Block 0 only | `0.0` | `28 / 44` | `0.00858, 0.03037, 0.09645, 0.05171` | `0.01040, 0.08557, 0.16510, 0.08153` | Passes all 25 exactness/contract checks & Block 0; fails Blocks 1–3 pooled (`-154%` to `-634%`) & 10/10 regimes |
| `ctrl4_strong_baseline` | Exact encoder + exact C++ `Z`; greedy herding + exhaustive 1-swap over all 4 blocks | `0.0` | `28 / 44` | `0.01487, 0.00979, 0.01659, 0.02105` | `0.01691, 0.01419, 0.01981, 0.02879` | Passes all 25 exactness/contract checks; fails 3/4 pooled blocks (`-28.8%, -26.2%, -90.5%`), 3/4 worst-regime blocks (`-26.2%, -20.4%, -118.1%`), and 10/10 regimes |
| `ctrl5_multistart_1swap` | Exact encoder + exact C++ `Z`; 10-restart C++ 1-swap over all 4 blocks | `0.0` | `43 / 44` | `0.01079, 0.00768, 0.01247, 0.01161` | `0.01247, 0.01257, 0.01524, 0.01314` | Fails `pooled_support_uncertainty` (`0.011612 > 0.01105`, `-5.1%`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` with `0` exceptions:

- **`harbor run -a oracle`**: `reward = 1.0` (`44/44` pass), verify runtime **`53.094s`** (total job `69s`), peak combined memory **`441.0 MiB`** (`< 3072 MiB`), timeout margin **`11.3×`** (`600.0s / 53.094s >= 4×`).
- **`harbor run -a nop`**: `reward = 0.0` (`3/44` pass, `41/44` fail), verify runtime **`21.172s`** (total job `35s`).

### Oracle vs Strong Baseline vs Contract Limits (Headroom Table)

| Continuous SLA Axis | Limit | Harbor Oracle | Oracle Headroom | `ctrl4_strong_baseline` | `ctrl5_multistart_1swap` |
|---|---:|---:|---:|---:|---:|
| Pooled — Full-bin error (B0) | `0.01155` | `0.007503` | **+35.0%** | `0.014871` (**FAIL**) | `0.010788` (PASS) |
| Pooled — Length drift (B1) | `0.01195` | `0.005860` | **+51.0%** | `0.009789` (PASS) | `0.007678` (PASS) |
| Pooled — Next-depth change (B2) | `0.01315` | `0.008223` | **+37.5%** | `0.016591` (**FAIL**) | `0.012467` (PASS) |
| Pooled — Support uncertainty (B3) | `0.01105` | `0.009042` | **+18.2%** | `0.021046` (**FAIL**) | `0.011612` (**FAIL**) |
| Worst-regime — Full-bin error (B0) | `0.01340` | `0.008835` | **+34.1%** | `0.016907` (**FAIL**) | `0.012473` (PASS) |
| Worst-regime — Length drift (B1) | `0.01645` | `0.008609` | **+47.7%** | `0.014193` (PASS) | `0.012572` (PASS) |
| Worst-regime — Next-depth change (B2) | `0.01645` | `0.010967` | **+33.3%** | `0.019806` (**FAIL**) | `0.015239` (PASS) |
| Worst-regime — Support uncertainty (B3) | `0.01320` | `0.009915` | **+24.9%** | `0.028789` (**FAIL**) | `0.013141` (PASS) |

Every continuous SLA axis satisfies `>= 15%` fair oracle headroom (minimum binding headroom `+18.2%` pooled / `+24.9%` worst-regime), while both classical herding+1-swap (`ctrl4`) and 10-restart C++ 1-swap (`ctrl5`) fail `0.0`.

## 5. Verdict

**`ready_for_c`** — All Day-1 anonymity checks, real-BME-systems authenticity checks, 7 independent hidden families (44 cases across 200 real human nanopore windows + edge/invariant/anti-bypass probes), 5/5 wrong controls (`0.0`), and native Harbor 0.28.0 double baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) passed cleanly.
