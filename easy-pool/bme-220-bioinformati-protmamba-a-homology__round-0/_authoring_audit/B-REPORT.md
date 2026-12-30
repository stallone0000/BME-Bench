# Role B Blind Independent Grader & Real-BME-Systems Verification Report

- **Task ID**: `bme-220-bioinformati-protmamba-a-homology`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline execution, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Final Verdict**: `ready_for_c` (`harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `0` Harbor exceptions)

---

## 1. Strict Blind Pre-Check & Real-BME-Systems Authenticity Audit

All verifier code (`tasks/bme-220-bioinformati-protmamba-a-homology/tests/test.sh` and `tests/verify_hidden.py`) was designed, written, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or Role A's private artifacts.

- **Day-1 Anonymity & Provenance Leak Scan**: Passed (`ZERO_LEAKS` across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`). Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared path, or mirror URL leaks.
- **Container & Base Image Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user (required by Harbor), and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Verified. The task integrates directly with the real upstream homologous protein FIM sequence batcher (`core.utils.tokenizer`, `core.fim.SegmentBatch.apply`, `core.fim.SpanBatch.split_sequences`) and positional selective state-space calibration front end (`core.modules.PositionBlock.forward`, `core.modules.calibrate`), requiring a coupled multi-timescale causal state-space quantization archive under strict bit-level packing, refinement budget (`k <= 4` per 32-token lane tile), excursion (`max|E| <= 1.30`), moved-residue readout, and inter-chain handoff constraints.
- **Contract Clarity**: `environment/CONTRACT.md` is mathematically unambiguous, self-consistent, and matches the starter `core/` implementation on every interface, coordinate, bit-layout, and scoring definition.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container architecture (`tests/test.sh` + `tests/verify_hidden.py`, zero network access, clean `trap cleanup EXIT`, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).

**9 Hidden Verification Families (39 Mandatory Checks Total)**:

| # | Family | Cases | Purpose |
|---|---|---:|---|
| 1 | `frozen_integrity_and_interface` | 5 | Exact SHA-256 verification of frozen files (`core/__init__.py`, `core/utils.py`) and frozen prefixes (`core/fim.py` through `def pack(rows, spans):\n`, `core/modules.py` through `def compress(ids, positions, key):\n`), clean import with empty stdout. |
| 2 | `anti_bypass_integration` | 5 | Wraps `core.utils.tokenizer`, `SegmentBatch.apply`, `SpanBatch.split_sequences`, `core.modules.calibrate`, and `PositionBlock.forward`. Verifies `pack()` reflects `SegmentBatch.apply` output perturbation, and tests `compress()` against two live `calibrate()` signal perturbations (negated/shifted `X` + rotated `A/B/C`, and 25% exact integer `X` injection verifying `Q == X` with zero integer refinements). |
| 3 | `sequence_coordinates_and_edge_cases` | 9 | Full-domain coordinate, format, non-mutation, and excursion checks: minimum 1-residue row (`N=2`, 30 tail slots), all 25 AA codes (`4..28`) with heavy gaps/lowercase insertions (`key=2^31-1`), 5 touching full-relocation spans, exact max cleaned length `1024`, exact max row count `192`, zero-moved-residue family, and exact tile boundaries (`N=32, 33, 64`). |
| 4 | `determinism_and_statelessness` | 1 | Bit-identical `pack` and `compress` reproducibility after intervening unrelated families and different keys, plus key-sensitivity check. |
| 5 | `regime_short_multi_chain_handoff` | 3 | Scored families `S01` (162 gapped chains, `N=11469`), `S02` (exact max 192 chains, `N=11545`), `S03` (138 unequal chains, `N=9243`) — high chain-handoff density stress. |
| 6 | `regime_long_homolog_slow_drift` | 3 | Scored families `S04` (15 chains incl. exact len `1024`, `N=12622`), `S05` (exact max `N=16384` / 512 full tiles), `S06` (11 long sparse chains, `N=9612`, density `0.0690`) — long-horizon slow-state accumulation stress. |
| 7 | `regime_clustered_dense_fim_blocks` | 3 | Scored families `S07` (100% full-relocation rows creating multi-tile moved blocks, `N=11772`, density `0.1402`), `S08` (5 touching spans per masked row, `N=11777`, density `0.1367`), `S09` (giant contiguous spans crossing tile boundaries, `N=10881`, density `0.1374`) — severe `k<=4` per-tile moved-readout pressure. |
| 8 | `regime_bimodal_nonstationary_repeats` | 3 | Scored families `S10` (coiled-coil/poly-Q/poly-G repeats + rare AAs `X,B,U,Z,O`, `N=9964`), `S11` (bimodal 12–28 aa fragments + 560–920 aa giants, `N=11269`), `S12` (lower length boundary `N=7597`, edge-pinned spans) — non-stationary correlated/periodic input stress. |
| 9 | `suite_aggregate_and_resources` | 7 | All 5 unweighted 12-family suite mean ceilings, peak RSS `<= 3 GiB`, and total wall-time budget. |

- **12-Family Scored Suite Invariants**: Every `N in [7597, 16384]` (`[7000, 16384]`), every moved density in `[0.0690, 0.1402]` (`[0.06, 0.15]`), unweighted suite mean moved density = **`0.10911`** (`[0.10, 0.12]`).

---

## 3. Wrong-Control Discrimination Matrix (Private `b-controls/`)

All 8 independent wrong controls were evaluated against the frozen hidden verifier inside Docker (`--cpus=2`, thread caps = 2). **Every wrong control scored `0.0`**, including four strong, bug-free C++ baselines implementing weighted 1-step error-feedback and exact global backward 3×3 Riccati LQR + forward greedy + full-tile re-rollout best-4 refinement.

| Control | Description | Reward | Pass / 39 | Fast (`<=0.0354`) | Inter (`<=0.0356`) | Slow (`<=0.0376`) | Moved (`<=0.0122`) | Handoff (`<=0.00756`) | Max `|E|` (`<=1.30`) | Failing Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 7 / 39 | — | — | — | — | — | — | 8/9 families (all except frozen/resources) |
| `ctrl2_standalone_bypass` | Full C++ Riccati solver bypassing `SpanBatch`/`tokenizer` & `calibrate` | **0.0** | 8 / 39 | — | — | — | — | — | — | 7/9 families (caught by anti-bypass & trace checks) |
| `ctrl2b_dummy_cal_bypass` | Compliant `pack()` + dummy `calibrate()` call ignored internally | **0.0** | 21 / 39 | — | — | — | — | — | — | Caught by `compress_signal_perturbation_response` & `compress_exact_integer_X_invariant` |
| `ctrl3_decoupled_static` | Compliant API, nearest-integer + top-4 fractional refinement (no feedback) | **0.0** | 12 / 39 | 0.04969 (FAIL) | 0.21393 (FAIL) | 1.42689 (FAIL) | 0.55706 (FAIL) | 0.57271 (FAIL) | 6.189 (FAIL) | 7/9 families (all 5 axes + excursion fail) |
| `ctrl4a_strong_myopic_ef` | Strong C++ weighted 1-step error-feedback + greedy tile re-rollout top-4 ref | **0.0** | 23 / 39 | 0.04337 (FAIL) | 0.03778 (FAIL) | 0.03113 (pass) | 0.02511 (FAIL) | 0.01783 (FAIL) | 1.083 (pass) | All 4 scored regimes (12/12 families) + 4/5 suite axes |
| `ctrl4b_strong_lqr_riccati` | Strong C++ exact global backward 3×3 Riccati LQR + forward greedy + tile top-4 ref | **0.0** | 23 / 39 | 0.04027 (FAIL) | 0.03602 (FAIL) | 0.03167 (pass) | 0.02504 (FAIL) | 0.01513 (FAIL) | 1.086 (pass) | All 4 scored regimes (12/12 families) + 4/5 suite axes |
| `ctrl4c_riccati_tuned1` | Weight-tuned Riccati LQR (`w_moved=30, w_handoff=80`) | **0.0** | 23 / 39 | 0.03417 (pass) | 0.03701 (FAIL) | 0.04245 (FAIL) | 0.02238 (FAIL) | 0.01152 (FAIL) | 1.244 (pass) | All 4 scored regimes (12/12 families) + 4/5 suite axes |
| `ctrl4d_riccati_tuned2` | Aggressive weight-tuned Riccati LQR (`w_moved=60, w_handoff=150`) | **0.0** | 23 / 39 | 0.03438 (pass) | 0.03747 (FAIL) | 0.04384 (FAIL) | 0.02192 (FAIL) | 0.01181 (FAIL) | 1.269 (pass) | All 4 scored regimes (12/12 families) + 4/5 suite axes |

Even exact continuous-relaxation backward Riccati LQR + per-tile greedy refinement hits a sharp Pareto wall well above the `moved` (+80–105% over ceiling) and `handoff` (+52–100% over ceiling) ceilings while trading off `fast`/`intermediate`/`slow`.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker` with `-a oracle` and `-a nop`:

- **Harbor `oracle`**: `reward.txt = 1.0`, `39/39` checks passed, `0` Harbor exceptions, verifier wall time = **`47.64 s`** (timeout `600.0 s` = **12.6×** safety margin), peak RSS = **`674.25 MiB`** (`<= 3072 MiB` budget).
- **Harbor `nop`**: `reward.txt = 0.0`, `7/39` checks passed (`32` failed cleanly), `0` Harbor exceptions, verifier wall time = **`0.931 s`**, peak RSS = **`493.90 MiB`**.

### Oracle vs Strong Baseline vs Contract Ceilings (Suite & Worst-Family Headroom)

| Metric | Oracle (Suite Mean) | Suite Ceiling | Suite Headroom | Strongest Control (`ctrl4c`/`ctrl4b`) | Oracle Worst Family | Family Ceiling | Worst-Family Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast MSE (`j=0`) | `0.028657` | `0.035400` | **19.05%** | `0.03417` / `0.04027` | `0.029486` (`S04`) | `0.036600` | **19.44%** |
| Intermediate MSE (`j=1`) | `0.028669` | `0.035600` | **19.47%** | `0.03701` / `0.03602` | `0.029856` (`S08`) | `0.036900` | **19.09%** |
| Slow MSE (`j=2`) | `0.030404` | `0.037600` | **19.14%** | `0.04245` / `0.03167` | `0.031411` (`S02`) | `0.039000` | **19.46%** |
| Moved Residue MSE | `0.010259` | `0.012200` | **15.91%** | `0.02238` / `0.02504` | `0.012590` (`S05`) | `0.015350` | **17.98%** |
| Handoff MSE | `0.006080` | `0.007560` | **19.57%** | `0.01152` / `0.01513` | `0.006546` (`S09`) | `0.008200` | **20.17%** |
| Max Excursion `|E|` | `1.08553` | `1.30000` | **16.50%** | `1.2437` / `1.0861` | `1.08553` (`S11`) | `1.30000` | **16.50%** |

Every single continuous SLA sits cleanly inside the `15%–24%` fair oracle headroom band while all 8 wrong controls decisively fail `0.0`.
