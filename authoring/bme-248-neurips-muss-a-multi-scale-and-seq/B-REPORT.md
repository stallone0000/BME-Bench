# Role B Blind Independent Verification Report (Round 1)

- **Task ID**: `bme-248-neurips-muss-a-multi-scale-and-seq`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution per `task.toml` and `CONTRACT.md`)
- **Status**: `ready_for_c`
- **Blind Independence**: Strictly enforced. `tasks/bme-248-neurips-muss-a-multi-scale-and-seq/solution/` was never read; the hidden verifier (`tests/test.sh` and `tests/verify_multiome.py`) was designed, calibrated, and frozen strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`.

---

## 1. Pre-Check: Anonymity, Provenance, & Real-BME-Systems Authenticity

1. **SHA-256 & Byte Verification**: All 8 agent-visible files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/assay.py`, `environment/encoder.py`, `environment/layers.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) match `PUBLIC-HANDOFF.md` byte-for-byte.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Pattern audit across `instruction.md`, `task.toml`, `environment/**`, and newly written `tests/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub leaks and zero local usernames/hostnames/internal paths/mirror URLs.
3. **Container & Runtime Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` with default `root` user and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
4. **Real-BME-Systems Authenticity**: Confirmed genuine computational systems biology inverse problem coupled to the real upstream chromatin-peak-to-gene-expression ISAB transformer (`PanelGEXModel` in `encoder.py` + `PeakGeneDistanceBias`, `PeakSelfAttnLayer`, `PeakGeneLayer`, `PoissonCountHead` in `layers.py`).
5. **Contract Clarity**: `CONTRACT.md` specifies unambiguous tensor shapes, `assay.register` pose convention (verified exact across all 72 poses), strip bijection encoding `C = 72*d + j`, monitoring requirements, probe specifications, and exact float64 scoring formulas and ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | SHA-256 | Role |
|---|---|---|
| `tests/test.sh` | `88c43f1316134cbe5c148b6fb1ab44d489d4469c00a165839a0c9924d3e23616` | Harbor 0.28.0 main-container entrypoint (`trap cleanup EXIT`, `/dev/null` stdin, thread caps, crash-safe fallback to `reward.txt=0.0` + `results.json`) |
| `tests/verify_multiome.py` | `4abe4a54249a5e5f8abd404e5aba384ba000fd0f307efa54dd96ae7d0f3e1b16` | Standalone verifier executing 31 mandatory checks across source integrity, 8 unscored integrity probes, 12 hidden regimes (96 scored batches = 15,360 fields), 6 pooled SLAs, and peak VmHWM budget |

### Verification Families (31 Mandatory Cases)
1. **`source_integrity` (4 cases)**:
   - Exact SHA-256 of `/workspace/layers.py` and `/workspace/assay.py`.
   - Exact byte-prefix SHA-256 (`8614b849...`, 8,946 bytes) of `/workspace/encoder.py` immediately preceding `    def reconstruct(`.
   - Callable signature verification of `PanelGEXModel.reconstruct(self, batch)`.
2. **`integrity_probes` (8 cases, unscored for accuracy, all invariants enforced)**:
   - `probe_tiny_example` (`N=1, H=3, K=2, P=3, G=4, M=1, W=1`).
   - `probe_standard_12` (`N=12, H=6, K=16, P=192, G=96, M=24, W=4`).
   - `probe_calibration_sensitivity`: same `N=12` input on alternate frozen weights (`pred_head.softmax_output.weight` negated, `cross_gene_to_peak.v_proj.weight` rows reversed); requires `mean|dp| > 0.015` or `code_changed > 0.05`.
   - `probe_high_ambient_035`: `N=12` with `ambient = 0.35`.
   - `probe_determinism_repeat`: exact repeat of `probe_standard_12` after unrelated `probe_high_ambient_035`; requires `max|dp| <= 1e-12`, `max|de| <= 1e-12`, and exact pose equality.
   - `probe_zero_fields_missing_round`: `N=12` with 4 all-zero fields plus all-zero RNA round 1 across all fields.
   - `probe_capped_binary`: `N=12` with counts capped at 1 per feature.
   - `probe_amplified_25x`: `N=12` with counts amplified 25-fold.
3. **Per-Call Runtime & Anti-Bypass Monitoring (enforced on all 104 calls)**:
   - PyTorch forward hooks on `model`, `model.encoder_layers[-1]`, and `model.pred_head` verify exact positional token tensors from `assay.tokens(panel)` in order, no `unseen_gene_mask`, CPU execution, valid `PoissonCountHead` output, and intact hook handles.
   - Deep SHA-256 immutability checks on all model parameters/buffers/mode and the entire input `batch` dictionary/arrays.
   - Empty `stdout` check, subprocess spawn blocking (`subprocess.Popen`, `os.system`, `os.fork`), ordinary `np.ndarray` types, shapes, dtypes, finiteness, simplex tolerance `1e-5`, strict zero boundary edges `e[:,-1,:,0] == 0` and `e[:,:,-1,1] == 0`, valid code bounds `[0, 72W-1]`, and exact per-strip per-round bijections.
4. **12 Adversarial Hidden Regimes (`R01`–`R12`, 8 independent batches x `N=160` fields each = 96 batches / 15,360 fields)**:
   - `R01_canonical_multiome`: Balanced baseline multiome with strip-shared tissue prevalence, shared cell size, smooth capture + dropout patches, strip-switching RNA transcriptional activity dispersion, strip-by-round reagent delivery drops, and batch/field feature efficiencies.
   - `R02_high_ambient_soup`: Elevated ambient contamination (`ambient = 0.21`).
   - `R03_severe_reagent_drop`: Severe abrupt strip-by-round reagent delivery failure (`0.10x` dropped round).
   - `R04_heavy_field_gain_drift`: Strong batch and field feature efficiency drift (`sig_gb=0.60, sig_gf=0.70`).
   - `R05_bursty_activity_switches`: Wide abrupt strip-to-strip transcriptional activity dispersion switches (`sig_act in [0.18, 1.38]`).
   - `R06_contiguous_dropout_patches`: Heavy multi-site contiguous spatial capture dropout patches (`patch_rate=1.15, atten=0.10`).
   - `R07_anisotropic_layered_tissue`: Strong directional tissue anisotropy (`J_h=1.42, J_v=0.52`, randomly transposed per batch).
   - `R08_infiltrated_isolated_cells`: High isolated-cell infiltration (`p_iso=0.14`) inside coherent domains.
   - `R09_sparse_atac_rna_rescue`: Low ATAC depth (`L_atac=1.45`) with richer RNA requiring accurate cross-modal fusion.
   - `R10_edge_crop_shifts`: Pose distribution biased toward corner/edge crops maximizing out-of-anchor RNA-RNA overlap.
   - `R11_high_channel_noise`: Elevated per-site local channel depth noise (`sig_loc=0.50`).
   - `R12_compound_adversarial`: Simultaneous ambient soup, reagent drop, field gain drift, dropout patches, and anisotropic domains.
5. **`pooled_sla` (6 cases)** & **`resource_budget` (1 case)**: Unweighted mean across all 12 regimes checked against `CONTRACT.md` pooled ceilings, plus Linux `/proc/self/status` `VmHWM <= 3,145,728 KiB` (3 GiB).

---

## 3. Independent Wrong-Control Discrimination Matrix (6 Controls)

All 6 controls were executed in isolated containers (`--rm --cpus=2 --memory=4g`, thread-capped) from `authoring/bme-248-neurips-muss-a-multi-scale-and-seq/b-controls/r1/` against the exact frozen `/tests/test.sh`:

| Control | Description | Reward | Checks (Pass/Total) | Link (`<=0.1013`) | Frame (`<=0.390`) | Sparse (`<=0.734`) | Held-out RMS (`<=1.405`) | Bnd Miss (`<=0.168`) | False Bnd (`<=0.251`) | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 4/5 | — | — | — | — | — | — | Fails `probe_tiny_example` (`NotImplementedError`) |
| `ctrl2_standalone_bypass` | Valid shapes/bijections without calling `PanelGEXModel` | **0.0** | 4/5 | — | — | — | — | — | — | Caught by forward-hook monitor (`model=0, last_layer=0, pred_head=0`) |
| `ctrl3_decoupled_naive` | Calls `assay.profiles`, zero-shift identity pose, independent Poisson site posteriors | **0.0** | 14/31 | 0.7535 | 0.9966 | 1.1647 | 2.5146 | 0.0279 | 0.7960 | Fails 12/12 regimes & 5/6 pooled axes |
| `ctrl4_strong_competent_baseline` | Calls `assay.profiles`, batch-gain EM, exact ATAC-RNA log-BF + depth correlation + Hungarian strip bijection, isotropic MF smoothing, independent-marginal edges | **0.0** | 14/31 | 0.2269 | 0.5505 | 0.7672 | 1.5388 | 0.0336 | 0.5226 | Fails 12/12 regimes & 5/6 pooled axes |
| `ctrl5_strong_lbp_bethe_baseline` | Same as `ctrl4` upgraded with isotropic Potts LBP + Bethe pairwise edge posteriors (still lacks cross-round RNA-RNA out-of-anchor/activity coupling & field-gain EM) | **0.0** | 14/31 | 0.2260 | 0.5494 | 0.7628 | 1.5396 | 0.0396 | 0.4833 | Fails 12/12 regimes & 5/6 pooled axes |
| `ctrl6_r0_winner` | Archived Round-0 winning `gpt-6.2-sol medium` implementation (`a-controls/r0_winner`) | **0.0** | 14/31 | 0.7535 | 0.8747 | 0.8838 | 1.8674 | 0.1512 | 0.3326 | Fails 12/12 regimes & 5/6 pooled axes |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker -p tasks/bme-248-neurips-muss-a-multi-scale-and-seq -a {oracle,nop}`:

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` Harbor exceptions, `31/31` cases passed, verifier elapsed **`62.549 s`** (Harbor total `1m 20s`; `9.59x` below `verifier.timeout_sec = 600.0`), peak `VmHWM = 692,372 KiB` (`676 MiB`, `4.54x` below `3 GiB` limit).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` Harbor exceptions, `4/5` passed (fails `probe_tiny_example` with `NotImplementedError`), verifier elapsed `0.018 s` (Harbor total `16 s`).

### Oracle vs Strong Baseline vs Contract Ceilings & Headroom

| Axis | `ctrl5` Strong LBP Baseline (Pool) | Oracle Pool | Pool Ceiling | Pool Headroom | Oracle Max Regime | Max-Regime Ceiling | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Link error | 0.2260 (FAIL) | **0.0760** | 0.1013 | **+25.02%** | **0.1094** | 0.1590 | **+31.21%** |
| Frame error | 0.5494 (FAIL) | **0.2995** | 0.3900 | **+23.22%** | **0.3555** | 0.4980 | **+28.62%** |
| Sparse state | 0.7628 (FAIL) | **0.6079** | 0.7340 | **+17.18%** | **0.6593** | 0.8150 | **+19.10%** |
| Held-out RMS | 1.5396 (FAIL) | **1.0301** | 1.4050 | **+26.68%** | **1.1549** | 1.6800 | **+31.26%** |
| Boundary miss | 0.0396 | **0.1333** | 0.1680 | **+20.68%** | **0.1407** | 0.1940 | **+27.50%** |
| False boundary | 0.4833 (FAIL) | **0.1831** | 0.2510 | **+27.07%** | **0.2103** | 0.2870 | **+26.72%** |

All 12 continuous SLAs (6 pooled + 6 worst-regime) satisfy `>= 15%` fair oracle headroom (`+17.18%` to `+31.26%`), with binding axes squarely in the `17%–25%` sweet spot, while all 6 wrong controls (including two strong competent baselines and the archived Round-0 winning strategy) fail decisively with `0.0`. Temporary verification Docker image `bmebench-b-bme-248-neurips-muss-a-multi-scale-and-seq:verify` has been removed and zero orphaned containers remain.
