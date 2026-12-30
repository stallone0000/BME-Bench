# Role B Independent Verification Report — `bme-248-neurips-muss-a-multi-scale-and-seq`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, calibrated, and froze the complete independent hidden verifier (`tasks/bme-248-neurips-muss-a-multi-scale-and-seq/tests/test.sh` and `tests/grader.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or any private Role A files.
- **Public SHA-256 & Day-1 Anonymity Audit**: All 8 public task files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. Regex/source audit confirmed zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs in `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and matches `task.toml` (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: Verified authentic upstream chromatin-to-expression encoder (`PanelEncoder`, `PanelGEXModel`, `PeakGeneDistanceBias`, `compute_peak_gene_dist`, `PeakSelfAttnLayer`, `PeakGeneLayer`, `PoissonCountHead`) coupled via `assay.profiles(self, batch['panel'])` to a genuine multi-modal spatial reconstruction inverse problem (rigid frame/offset recovery over 72 poses across 3 disjoint RNA rounds, per-field/batch feature-efficiency distortion, shared ambient contamination, shared cell-size depth coupling, spatially correlated capture dropout, anisotropic/irregular domains + isolated cells, held-out unmeasured transcript abundance, and joint pairwise edge uncertainty).

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented in `tests/test.sh` + `tests/grader.py` (17 hidden families, 176 mandatory checks; fresh on-the-fly deterministic generation with prime-strided seeds from `BASE_SEED=784319`; offline CPU execution; `trap cleanup EXIT`; always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).

| Family | Scope | Mandatory Checks |
|---|---|---|
| `F01_source_integrity` | Immutable workspace contract | Exact SHA-256 of `layers.py` and `assay.py`; byte-for-byte prefix of `encoder.py` before `def reconstruct(` |
| `F02_instrument_antibypass` | Live forward-pass & anti-bypass | PyTorch hooks on `model`, `model.encoder_layers[-1]`, `model.pred_head` confirming exact `assay.tokens(panel)` forward pass; parameter/buffer immutability; weight-perturbed instrument sensitivity probe proving predictions genuinely use `self` |
| `F03_boundary_and_stability` | Boundary, edge-case & schema invariants | Adversarial edge batch (all-zero ATAC field, all-zero RNA round, all-zero all-channel field, single-count field, 25× extreme burst counts, ambient 0.35) + small `smoke.py` shape; ordinary `np.ndarray` tuple, finite `[0,1]` values, `sum(p)==1 ± 1e-5`, exact zero border edges `e[:,-1,:,0]==0` & `e[:,:,-1,1]==0`, integer `pose in 0..71`, zero stdout, zero in-place batch mutation |
| `F04_determinism_stateless_memory` | Reproducibility, isolation & RAM | Exact repeat determinism (`<= 1e-12`, 0 pose diffs), zero cross-batch state leakage across heterogeneous batches, peak RSS `VmHWM <= 3 GiB` |
| `F05_R01_balanced_gp` … `F16_R12_combined_stress` | 12 adversarial hidden regimes × 8 independent batches (`N=160, H=6, K=16, P=192, G=96, M=24` = 96 batches) | Per-batch live forward-hook + schema/zero-stdout/immutability invariants + single-regime ceilings (`<= 0.300, 0.800, 1.380, 0.165, 0.335`) |
| `F17_pooled_contract_sla` | Pooled 12-regime contract SLAs | Unweighted 12-regime mean (`<= 0.210, 0.650, 1.218, 0.144, 0.278`) and global single-regime maxima |

### The 12 Independent Hidden Regimes
1. `R01_balanced_gp`: Smooth GP spatial domains, balanced ATAC/RNA sparsity, moderate ambient (`0.12`), mixed batch + field gains.
2. `R02_atac_dropout`: Severe spatially correlated ATAC capture dropout patches (`drop_prob=0.70`, `depth_a=1.8`).
3. `R03_strong_field_gains`: Irregular Voronoi domains with strong per-field feature efficiency distortion (`gain_field=1.10`).
4. `R04_strong_batch_gains`: Smooth GP domains with strong systematic batch-level feature efficiency distortion (`gain_batch=1.25`).
5. `R05_high_ambient`: Elevated shared ambient contamination (`ambient=0.28`) with state-skewed blank compositions.
6. `R06_aniso_vertical`: Strong vertical directional correlation (`sy=2.45, sx=0.65`).
7. `R07_aniso_horizontal`: Strong horizontal directional correlation (`sy=0.65, sx=2.45`).
8. `R08_isolated_cells`: High density of isolated single-cell islands (`iso=0.14`) embedded in Voronoi domains.
9. `R09_skewed_prior`: Strongly imbalanced latent cell-state abundances (`prior_conc=0.80`).
10. `R10_cell_size_sparse_rna`: Sparse RNA rounds (`depth_r=1.7`) coupled by strong shared cell-size variation (`cell_sig=1.10`).
11. `R11_rna_asym_dropout`: Asymmetric RNA round attenuation (`depth_r=(2.9, 1.3, 2.9)`) with spatially correlated RNA dropout.
12. `R12_combined_stress`: Combined anisotropic Voronoi domains, isolated cells, skewed prior, elevated ambient (`0.17`), ATAC+RNA capture dropout, and strong batch+field gains.

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)
All wrong-control scripts are stored privately in `authoring/bme-248-neurips-muss-a-multi-scale-and-seq/b-controls/` and executed against the exact frozen `tests/test.sh` inside isolated 2-CPU containers.

| Candidate | Description | Reward | Cases (Pass/Total) | Failed Families | Frame Err (Pool/Max) | Sparse State (Pool/Max) | Held-out RMS (Pool/Max) | B-Miss (Pool/Max) | F-Bound (Pool/Max) | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (Harbor 0.28.0)** | Reference solution via `harbor run -a oracle` | **1.0** | **176/176** | **0/17** | **0.1317 / 0.1815** | **0.5018 / 0.5582** | **0.9245 / 1.0468** | **0.1096 / 0.1222** | **0.1724 / 0.1982** | **40.8** |
| **Control 1: `nop`** | Untouched starter workspace (`NotImplementedError`) | **0.0** | 3/4 | 16/17 | — | — | — | — | — | 1.4 |
| **Control 2: `standalone-bypass`** | Valid outputs computed without invoking `self.forward` | **0.0** | 3/4 | 16/17 (`F02`) | — | — | — | — | — | 1.5 |
| **Control 3: `decoupled-naive`** | Calls `profiles()`, ignores ambient/gains/spatial/cell-size | **0.0** | 120/176 | 13/17 | 0.7753 / 0.8445 | 1.0249 / 1.0851 | 1.6108 / 1.7617 | 0.0257 / 0.0290 | 0.7030 / 0.7450 | 12.0 |
| **Control 4: `strong-competent-baseline`** | Ambient-aware + 2-pass iterative 8×8 pose + empirical prior + damped isotropic BP + indep edges (no gains/cell-size/pairwise edges) | **0.0** | 140/176 | 13/17 | **0.4723 / 0.6365** (FAIL) | **0.7891 / 1.0348** (FAIL) | **1.3870 / 2.0668** (FAIL) | 0.1048 / 0.1520 | **0.3537 / 0.4093** (FAIL) | 133.9 |
| **Control 5: `batchgain-iter-baseline`** | Control 4 + batch-level MM gain estimation (still omits per-field gains, cell-size, anisotropy, pairwise edges) | **0.0** | 154/176 | 12/17 | **0.3962 / 0.5107** (FAIL) | **0.6762** / 0.7678 (FAIL) | 1.0642 / 1.3120 | 0.0818 / 0.1061 | **0.3350 / 0.4007** (FAIL) | 143.2 |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, total job runtime `60s`, verifier execution `40.761s` (`verifier.timeout_sec = 600.0s` = **14.7×** verify time), peak RSS `659.63 MiB` (`21.5%` of 3 GiB budget).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, total job runtime `18s`, verifier execution `0.088s`.

| Axis | Contract Pool Max | Oracle Pool | Pool Headroom | Contract Regime Max | Oracle Max Regime | Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Frame error | 0.210 | 0.1317 | **+37.3%** | 0.300 | 0.1815 | **+39.5%** |
| Sparse state | 0.650 | 0.5018 | **+22.8%** | 0.800 | 0.5582 | **+30.2%** |
| Held-out expression RMS | 1.218 | 0.9245 | **+24.1%** | 1.380 | 1.0468 | **+24.1%** |
| Boundary miss | 0.144 | 0.1096 | **+23.9%** | 0.165 | 0.1222 | **+25.9%** |
| False boundary | 0.278 | 0.1724 | **+38.0%** | 0.335 | 0.1982 | **+40.8%** |

Every continuous axis satisfies `>= 15%` oracle headroom (with the three binding axes sitting cleanly at `+22.8%`, `+24.1%`, and `+23.9%`), while all 5 wrong controls—including two strong multi-pass iterative BP baselines—fail decisively (`0.0`). Status: **`ready_for_c`**.
