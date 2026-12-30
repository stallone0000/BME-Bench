# Role B Blind Independent Verifier Report — `bme-195-naturemethod-tissue-reconstruction`

## 1. Pre-Check & Authenticity Audit (Blind Phase)

- **Strict Blindness**: Designed, calibrated, implemented, and froze `tasks/bme-195-naturemethod-tissue-reconstruction/tests/` (`test.sh`, `verify_suite.py`, `hidden_regimes.py`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`, without reading `solution/` or Role A's authoring files.
- **Day-1 Anonymity & Provenance Scan**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal storage paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. Upstream MIT notice preserved in `tests/LICENSE`.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default root user and CPU thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`). Temporary manual verification image `bmebench-b-bme-195-naturemethod-tissue-reconstruction:verify` was removed after control runs; zero orphaned containers remain.
- **Real-BME-Systems Authenticity**: Authentic spatial-transcriptomics / proximity-capture tissue reconstruction inverse problem integrated directly into the upstream diffusion inference stack (`models/sampling.py` `NoiseModel` + `iterate_sampling`, `models/engine.py` `Section`, `models/self_attention.py` `SelfAttention`, `models/model.py` `Model`). Requires exact joint multivariate Gaussian (warped two-scale spatial covariance + `kind`/`lane` random-effect confounders + heteroscedastic noise) and dual-scale Poisson proximity-capture (`broad` + `narrow` with per-nucleus `efficiency` and `ambient` background) inference under strict causal evidence boundaries.
- **Contract Clarity**: `environment/CONTRACT.md` is unambiguous across all forward laws, array shapes/dtypes, read-only rules, evidence-arrival schedule ($t=8 \to 1$), tie-breaking, and float64 scoring ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 mounts `tests/` at `/tests/` inside the `main` container after agent exit and executes `/tests/test.sh`.
- **Isolated Execution**: `tests/test.sh` stages ONLY the three fixed harness files (`models/__init__.py`, `models/engine.py`, `models/sampling.py`) and the two editable submissions (`models/self_attention.py`, `models/model.py`) into a fresh `mktemp -d` directory cleaned via `trap cleanup EXIT`, then runs `verify_suite.py` in Python isolated mode (`python3 -I`) with `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2` and a hard 575 s timeout inside Harbor's 600 s limit.
- **Total Verification Surface**: **19 test families, 81 mandatory checks** (`reward.txt = 1.0` iff `81/81` pass, else `0.0`).

### Structural, Anti-Bypass, Causal, Symmetry & Resource Families (`F01–F06`, 16 checks)

| Family | Checks | What It Enforces |
|---|---:|---|
| `F01_deliverable_integrity` | 2 | Byte-for-byte SHA-256 verification of `models/__init__.py`, `models/engine.py`, `models/sampling.py`; confirms both `models/self_attention.py` and `models/model.py` differ from starter digests. |
| `F02_anti_bypass_architecture` | 2 | Clean isolated import of `Model` and `SelfAttention` with no extra `/workspace` files; runtime instrumentation proving `SelfAttention` is instantiated and invoked (or constructs computed state) during `Section.run()`. |
| `F03_interface_readonly_boundaries` | 3 | Read-only NumPy inputs (`writeable=False`), real finite float64 `(Q,2)` outputs in `[-1,1]^2` without `requires_grad`, and envelope extremes: min `(M=24, Q=100, G=48)`, max `(M=128, Q=256, G=160)`, and near-edge coordinates (`±0.992`). |
| `F04_causal_evidence_boundaries` | 3 | Counterfactual capture perturbation proves zero lookahead at $t=8$ (`max|ΔP_8| <= 1e-9`) and $t=7,6,5$ (`max|ΔP_{7..5}| <= 1e-9`), and verifies genuine assimilation of both `broad` and `narrow` captures. |
| `F05_symmetry_determinism_isolation` | 3 | Determinism & zero cross-section state leakage (A→B→A `<= 1e-9`), non-monotonic int64 `kind`/`lane` identifier magnitude invariance, and anchor/query row-order permutation equivariance. |
| `F06_resource_and_thread_budget` | 3 | Peak RSS (`VmHWM`) `<= 3072 MiB`, total runtime `<= 570 s`, and `torch.get_num_threads() <= 2`. |

### Hidden Quantitative Clinical/Physical Regimes (`R01–R12` + `POOLED_SLA`, 65 checks across 120 sections)

Each of the 12 independent regimes contains 10 independent sections (120 sections total), synthesized procedurally with fixed seeds and exact float64/int64 forward observation laws strictly from `CONTRACT.md`:

1. `R01_cortical_aniso`: Folded cortical ribbon with laminar density gradient, uniform retention, strong anisotropic molecular `warp` (cond=2.3).
2. `R02_central_dropout`: Deformed tissue disk with central spatial-barcode dropout lesion and absent landmark labels.
3. `R03_unilateral_loss`: Density-gradient sheet with severe unilateral tag retention loss and absent landmark labels.
4. `R04_sparse_anchors`: Bilateral two-lobe tissue with ultra-sparse landmarks ($M=28, Q=175$) and absent landmark labels.
5. `R05_heavy_confounders`: Follicular clusters with strong cell-type (`amp[2]=2.5`) and lane (`amp[3]=2.1`) confounding, absent landmark labels, patchy dropout.
6. `R06_annulus_lumen`: Non-convex annular tissue with central vascular/ductal void and periodic striped barcode loss.
7. `R07_extreme_efficiency`: Dense tissue with >8x per-nucleus capture efficiency dynamic range (`eff` 0.35–2.85).
8. `R08_high_ambient`: C-shaped horseshoe tissue with high Poisson ambient background (`ambient=0.42` broad, `0.18` narrow) and patchy dropout.
9. `R09_low_gene_panel`: Folded cortical section with low gene panel width ($G=52 \ll N$) and peripheral barcode loss (`interior_only`).
10. `R10_heteroscedastic_noise`: Bilateral lobes with extreme heteroscedastic molecular noise (`noise` 0.35–1.55, ~20x variance ratio) and striped loss.
11. `R11_large_dense`: Large dense follicular section ($M=96, Q=236, N=332, G=120$) testing scaling and dense 8-NN contact resolution.
12. `R12_extreme_warp_offcenter`: Strongly off-center horseshoe section with reflecting anisotropic `warp` (cond=2.5), wide scale separation, and peripheral tag loss.

---

## 3. Wrong-Control Discrimination Matrix (4 Independent Controls)

All controls are stored privately under `authoring/bme-195-naturemethod-tissue-reconstruction/b-controls/` and executed against the frozen `/tests/test.sh` in Docker (`--rm --cpus=2`, 2-thread caps):

| Control | Description | Reward | Pass / Total | Structural `F01–F06` | Failed Regimes | Pooled Metrics (`mol / brd / loc / cnt / len`) |
|---|---|---:|---:|---|---:|---|
| `c1_nop` | Untouched starter `self_attention.py` & `model.py` | `0.0` | `14 / 81` | Fails `F01`, `F04` | `12 / 12` | `0.2785 / 0.1707 / 0.2785 / 0.9527 / 0.0610` |
| `c2_standalone_bypass` | Edits both files, leaves `SelfAttention` uncalled, standalone solver in `Model` | `0.0` | `15 / 81` | Fails `F02` (`init=0, methods=0`) | `12 / 12` | `0.2000 / 0.1454 / 0.1976 / 0.8180 / 0.0488` |
| `c3_decoupled_naive` | Calls `SelfAttention` + captures via cosine kNN & graph Laplacian smoothing, ignores confounders/`warp`/`efficiency`/`ambient` | `0.0` | `16 / 81` | Passes all `6 / 6` | `12 / 12` | `0.2322 / 0.1648 / 0.2422 / 0.7755 / 0.0419` |
| `c4_strong_competent_baseline` | Bug-free mixed-model `kind`/`lane` deconfounding + MDS/Procrustes + anchor-only GP MLE + exact Poisson capture MLE + Procrustes & quadratic tether (decoupled molecular/capture) | `0.0` | `39 / 81` | Passes all `6 / 6` | `12 / 12` | `0.1928 / 0.0147 / 0.0962 / 0.1380 / 0.0113` (fails **all 5** pooled ceilings) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively with `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `81 / 81` passed, `0` Harbor exceptions, verifier elapsed **`58.82 s`** (total Harbor job `78 s`; `verifier.timeout_sec = 600 s` gives **10.2x** margin over oracle verify time, exceeding `>= 4x`), peak RSS **`581.18 MiB`** (well below `3072 MiB`).
- **`nop`**: `reward.txt = 0.0`, `14 / 81` passed, `67` failed, `0` Harbor exceptions, verifier elapsed `2.06 s`.

### Pooled SLA Comparison & Oracle Headroom

| Metric | Ceiling | Oracle | Oracle Headroom | Strong Baseline (`c4`) | Baseline Margin |
|---|---:|---:|---:|---:|---:|
| Molecular (`t=8`) | `0.0320` | `0.02557` | **`20.10%`** | `0.19279` | `-502.47%` (FAIL) |
| Broad geometry (`t=5`) | `0.0110` | `0.00880` | **`19.97%`** | `0.01474` | `-34.00%` (FAIL) |
| Localization (`F`) | `0.0142` | `0.01049` | **`26.13%`** | `0.09617` | `-577.27%` (FAIL) |
| Contact loss (`F`) | `0.1370` | `0.10494` | **`23.40%`** | `0.13795` | `-0.70%` (FAIL) |
| Local length (`F`) | `0.0108` | `0.00838` | **`22.41%`** | `0.01133` | `-4.95%` (FAIL) |

### Per-Regime Oracle vs Strong Competent Baseline (`*` = exceeds regime ceiling)

| Regime | Oracle mol (`<=0.056`) | Base mol | Oracle brd (`<=0.0131`) | Base brd | Oracle loc (`<=0.01625`) | Base loc | Oracle cnt (`<=0.153`) | Base cnt | Oracle len (`<=0.0127`) | Base len |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R01_cortical_aniso` | `0.0233` | `0.1881*` | `0.0087` | `0.0147*` | `0.0106` | `0.1053*` | `0.1154` | `0.1500` | `0.0086` | `0.0114` |
| `R02_central_dropout` | `0.0282` | `0.3256*` | `0.0097` | `0.0148*` | `0.0118` | `0.1232*` | `0.0944` | `0.1296` | `0.0091` | `0.0124` |
| `R03_unilateral_loss` | `0.0229` | `0.1154*` | `0.0084` | `0.0138*` | `0.0110` | `0.0474*` | `0.1089` | `0.1399` | `0.0088` | `0.0115` |
| `R04_sparse_anchors` | `0.0242` | `0.1428*` | `0.0068` | `0.0122` | `0.0098` | `0.0636*` | `0.1159` | `0.1595*` | `0.0077` | `0.0105` |
| `R05_heavy_confounders` | `0.0312` | `0.2476*` | `0.0086` | `0.0135*` | `0.0107` | `0.1316*` | `0.1072` | `0.1401` | `0.0087` | `0.0119` |
| `R06_annulus_lumen` | `0.0225` | `0.1238*` | `0.0102` | `0.0153*` | `0.0105` | `0.0457*` | `0.0879` | `0.1112` | `0.0088` | `0.0115` |
| `R07_extreme_efficiency` | `0.0249` | `0.1501*` | `0.0101` | `0.0144*` | `0.0105` | `0.0646*` | `0.0815` | `0.1025` | `0.0087` | `0.0110` |
| `R08_high_ambient` | `0.0306` | `0.1730*` | `0.0083` | `0.0133*` | `0.0109` | `0.0823*` | `0.1093` | `0.1346` | `0.0078` | `0.0096` |
| `R09_low_gene_panel` | `0.0236` | `0.2639*` | `0.0095` | `0.0189*` | `0.0105` | `0.1563*` | `0.1076` | `0.1423` | `0.0085` | `0.0116` |
| `R10_heteroscedastic_noise` | `0.0245` | `0.2434*` | `0.0070` | `0.0128` | `0.0098` | `0.1400*` | `0.1145` | `0.1606*` | `0.0077` | `0.0109` |
| `R11_large_dense` | `0.0223` | `0.1690*` | `0.0091` | `0.0140*` | `0.0100` | `0.0586*` | `0.1106` | `0.1399` | `0.0082` | `0.0105` |
| `R12_extreme_warp_offcenter` | `0.0286` | `0.1707*` | `0.0092` | `0.0191*` | `0.0098` | `0.1356*` | `0.1061` | `0.1452` | `0.0081` | `0.0130*` |

- **Worst-regime oracle headroom**: `molecular` `44.31%` (`R05`), `broad` `21.95%` (`R06`), `localization` `27.58%` (`R02`), `contact` `24.23%` (`R04`), `local_len` `28.67%` (`R02`). Every continuous SLA exceeds `>= 15%` headroom and sits tightly in the `~20%–28%` calibration band.
- **Oracle invariance probes**: exact `0.0` diff on `zero_lookahead_t8`, `zero_lookahead_t7_to_t5`, `determinism_and_no_cross_section_leak`, and `label_id_magnitude_invariance`; `1.29e-7` mean diff on `row_order_permutation_equivariance`; `SelfAttention` executed (`init=1, methods=17`).

## 5. Verdict

`ready_for_c` — Independent blind verifier is complete, leak-free, discriminates all four wrong controls (`0.0`), and passes native Harbor 0.28.0 double baseline (`oracle = 1.0` in `58.82 s`, `nop = 0.0`, `0` exceptions).
