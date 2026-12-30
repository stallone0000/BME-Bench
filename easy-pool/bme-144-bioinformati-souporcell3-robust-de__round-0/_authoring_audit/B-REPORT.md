# Role B Independent Blind Verification Report (`bme-144-bioinformati-souporcell3-robust-de`)

## Verdict: `ready_for_c`

**Summary**:
- **Pre-check & Authenticity**: **PASS**. Zero provenance/anonymity leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`; all 10 SHA-256 digests match `PUBLIC-HANDOFF.md`; `Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default root user; `engine.rs` is an authentic upstream compiled Rust scRNA-seq demultiplexing operator (`calculate_q_for_current_cell`, annealed weights, `update_final_with_lock`); `CONTRACT.md` is unambiguous and internally consistent.
- **Wrong-Control Discrimination**: **PASS (6/6 independent wrong controls failed `0.0`)**. Every wrong control — including `ctrl4_strong_competent`, `ctrl5_strong_noburst`, and `ctrl6_strong_disc_exact_readout` (strong SVD + k-means++ + Binomial EM + doublet downweighting + rare-cluster locks paired with exact Bayes readout) — failed `0.0` across multiple biomedical families and pooled SLAs. In addition, the prior Round-0 oracle strategy failed `0.0` (`17/22` pass, `5/22` fail) on the same frozen suite prior to Role A's repair.
- **Native Harbor 0.28.0 Double Baseline**:
  - `oracle`: **`reward = 1.0`** (`22/22` pass, `0/22` fail), `0` Harbor exceptions, `1m 36s` total runtime (`74.345s` verifier time, `642.0 MiB` peak combined RSS; `verifier.timeout_sec = 600.0s = 8.07×` oracle verify time).
  - `nop`: **`reward = 0.0`** (`5/22` pass, `17/22` fail), `0` Harbor exceptions, `29s` total runtime (`13.365s` verifier time, `653.65 MiB` peak combined RSS).
- **Fair Oracle Headroom**: Every continuous pooled SLA achieves `17.37%–30.37%` headroom (`>= 15%` required), and every per-experiment discovery metric achieves `min_donor_recall = 1.0000` (`>= 0.80`) and `ARI = 1.0000` (`>= 0.835`).
- **Fresh-Seed Generalization Check**: On 12 completely unseen shifted seeds (`seed + 10000`), Role A's repaired oracle passed **12/12** experiments (`min_donor_recall = 1.0000`, `ARI = 1.0000` on all 12; `66.47s`; pooled headroom `18.4%–32.5%`), confirming genuine algorithmic repair with zero seed overfitting.

---

## 1. Independent Blind Verifier Design (`tasks/bme-144-bioinformati-souporcell3-robust-de/tests/`)

Built strictly from `CONTRACT.md` prior to inspecting `solution/` or `A-REPORT.md` and kept frozen across Role A's repair:

- **`tests/test.sh` & `tests/verify.py`**: Main-container Harbor 0.28.0 grader (`chmod +x`) with `trap cleanup EXIT`, CPU-only single-threaded execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`), fresh `rustc --edition=2021 -O` compilation of `trusted_engine.rs`, exact SHA-256 verification of `/workspace/bridge.py` and `/workspace/engine.rs`, probe equivalence verification of `/usr/local/bin/project`, and workspace immutability snapshotting.
- **`tests/isolated_worker.py`**: Loads `/workspace/cluster.py` or `/workspace/consensus.py` alone in a fresh temporary directory and fresh Python subprocess with `/workspace` and `/tests` scrubbed from `sys.path`, `RLIMIT_FSIZE = 64 MiB`, and RSS/runtime telemetry.
- **`tests/hidden_suite.py`**: 12 independent experiments across **6 adversarial biomedical regime families** (2 experiments each, total 22 mandatory checks including 4 `integrity_and_isolation` checks and 6 `pooled_and_resource_slas` checks), strictly within `CONTRACT.md` bounds (`K in [16, 32]`, `N in [900, 3000]`, `M in [2000, 4000]`, `L in [1000, 1500]`, `alt+ref in [0, 4]`, outbred Mendelian pedigrees preserving exact marginal `Binomial(2, freq)`, missingness independent of donor identity and doublet status, uniform readout singlets/unordered pairs, exact `rho+0.04`, `0.009` sequencing error, and `burst` repeat model):
  1. **`F1_imbalance`** (`F1_imbal_20`, `F1_imbal_28`): Severe discovery abundance skew (~32% rare donors with 26–40 singlets vs abundant donors).
  2. **`F2_relatedness`** (`F2_rel_zero_rate`, `F2_rel_sibs`): Multi-member nuclear families & sibships sharing 50% alleles IBD; includes boundary `rate = 0.0`.
  3. **`F3_doublets_asymmetric`** (`F3_dub_asym_18`, `F3_dub_asym_24`): High discovery doublet rate (`0.18–0.21`), high readout `prior` (`0.32–0.33`), strongly asymmetric `minor` (`0.19`).
  4. **`F4_celltype_sparse`** (`F4_ct_sparse_16`, `F4_ct_sparse_24`): 5–6 latent cell types with strong locus-module expression (`ct_strength = 0.75–0.78`) independent of donor identity.
  5. **`F5_ambient_burst`** (`F5_amb_burst_18`, `F5_amb_burst_22`): High ambient RNA (`rho = 0.13–0.15`, readout `0.17–0.19`), wide allelic bias (`het in [0.18, 0.82]`), heavy readout bursting (`burst = 0.60–0.66`) with elevated multi-read depth.
  6. **`F6_compound_large_k`** (`F6_large_30`, `F6_large_32`): Large-panel compound stress (`K = 30, 32`, `N = 2650, 2900`, `M = 3500, 3800`, `L = 1400, 1480`) combining all hazards simultaneously.

---

## 2. Wrong-Control Discrimination Matrix & Harbor Baselines

### Pooled Continuous SLAs (12 Experiments)

| System | Reward | Checks (P/T) | Dosage RMS (`<=0.139`) | Singlet NLL (`<=0.161`) | Doublet NLL (`<=2.50`) | Pair Error (`<=0.55`) | False Dub RMS (`<=0.217`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle` (repaired)** | **1.0** | **22/22** | **`0.1030` (+25.9%)** | **`0.1201` (+25.4%)** | **`1.7408` (+30.4%)** | **`0.4070` (+26.0%)** | **`0.1793` (+17.4%)** |
| Fresh-seed `oracle` (`+10000`) | 1.0 | 12/12 exp | `0.1017` (+26.9%) | `0.1191` (+26.0%) | `1.6872` (+32.5%) | `0.3878` (+29.5%) | `0.1772` (+18.4%) |
| Harbor `nop` | 0.0 | 5/22 | `0.3854` | `5.6080` | `5.6080` | `0.9949` | `0.9145` |
| Control 1: `ctrl1_nop` | 0.0 | 5/22 | `0.3854` | `5.6080` | `5.6080` | `0.9949` | `0.9145` |
| Control 2: `ctrl2_bypass` (tampered `engine.rs`) | 0.0 | 1/22 | — (blocked) | — (blocked) | — (blocked) | — (blocked) | — (blocked) |
| Control 3: `ctrl3_decoupled` | 0.0 | 5/22 | `0.1917` | `3.4289` | `9.6603` | `0.6937` | `0.2619` |
| Control 4: `ctrl4_strong_competent` | 0.0 | 5/22 | `0.1543` | `2.7909` | `8.6836` | `0.6221` | `0.2930` |
| Control 5: `ctrl5_strong_noburst` | 0.0 | 8/22 | `0.1543` | `2.4275` | `4.4243` | `0.5715` | `0.3322` |
| Control 6: `ctrl6_strong_disc_exact_readout` | 0.0 | 10/22 | `0.1543` (-11.0%) | `2.2687` (-1309.1%) | `3.4619` (-38.5%) | `0.5289` | `0.3110` (-43.3%) |
| Archived Round-0 `oracle` (pre-repair) | 0.0 | 17/22 | `0.1108` | `0.2974` (-84.7%) | `1.9003` | `0.4273` | `0.2001` |

*Control 6 (`ctrl6_strong_disc_exact_readout`)* pairs a strong competent discovery pipeline (variance-standardized TruncatedSVD + row normalization + KMeans++ + 12-iter Binomial EM + top-2 doublet downweighting + rare-cluster locks) with the exact Bayes-optimal `consensus.py`, yet still fails **12/22 checks** across **5/6 hidden biomedical families** (`F1_imbalance`, `F2_relatedness`, `F3_doublets_asymmetric`, `F4_celltype_sparse`, `F6_compound_large_k`) and **4/5 pooled SLAs**. Conversely, readout ablations on clean discovery previously confirmed that omitting any single readout physical mechanism (`burst`, `minor`, `rho + 0.04`, or `het`) fails `0.0`.

---

## 3. Harbor 0.28.0 `oracle` Per-Experiment Breakdown (22/22 PASS)

| Experiment | Family | Status | Min Recall (`>=0.80`) | ARI (`>=0.835`) | Dosage (`<=0.147`) | Singlet (`<=0.282`) | Doublet (`<=3.55`) | Pair Err (`<=0.745`) | False Dub (`<=0.303`) | Time (c/r s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F1_imbal_20` | `F1_imbalance` | PASS | `1.0000` | `1.0000` | `0.1045` | `0.0982` | `1.6142` | `0.3733` | `0.1621` | 2.84 / 0.76 |
| `F1_imbal_28` | `F1_imbalance` | PASS | `1.0000` | `1.0000` | `0.1092` | `0.1066` | `1.8350` | `0.4291` | `0.1682` | 4.44 / 0.91 |
| `F2_rel_zero_rate` | `F2_relatedness` | PASS | `1.0000` | `1.0000` | `0.0925` | `0.1066` | `1.6668` | `0.3850` | `0.1691` | 1.38 / 0.86 |
| `F2_rel_sibs` | `F2_relatedness` | PASS | `1.0000` | `1.0000` | `0.0968` | `0.1220` | `1.7862` | `0.4247` | `0.1812` | 3.42 / 1.24 |
| `F3_dub_asym_18` | `F3_doublets_asymmetric` | PASS | `1.0000` | `1.0000` | `0.0862` | `0.1424` | `1.7160` | `0.4026` | `0.1997` | 1.92 / 0.68 |
| `F3_dub_asym_24` | `F3_doublets_asymmetric` | PASS | `1.0000` | `1.0000` | `0.1075` | `0.1571` | `1.7810` | `0.4157` | `0.2085` | 3.90 / 0.95 |
| `F4_ct_sparse_16` | `F4_celltype_sparse` | PASS | `1.0000` | `1.0000` | `0.0843` | `0.0807` | `1.2717` | `0.3058` | `0.1466` | 1.91 / 0.48 |
| `F4_ct_sparse_24` | `F4_celltype_sparse` | PASS | `1.0000` | `1.0000` | `0.1054` | `0.1008` | `1.5922` | `0.3735` | `0.1694` | 7.05 / 0.52 |
| `F5_amb_burst_18` | `F5_ambient_burst` | PASS | `1.0000` | `1.0000` | `0.1035` | `0.1276` | `1.8622` | `0.4183` | `0.1867` | 1.64 / 0.55 |
| `F5_amb_burst_22` | `F5_ambient_burst` | PASS | `1.0000` | `1.0000` | `0.1071` | `0.1560` | `2.0800` | `0.4749` | `0.2026` | 3.85 / 0.68 |
| `F6_large_30` | `F6_compound_large_k` | PASS | `1.0000` | `1.0000` | `0.1201` | `0.1026` | `1.7127` | `0.4169` | `0.1638` | 3.84 / 1.26 |
| `F6_large_32` | `F6_compound_large_k` | PASS | `1.0000` | `1.0000` | `0.1184` | `0.1401` | `1.9711` | `0.4643` | `0.1938` | 4.77 / 1.17 |

- `integrity_and_isolation`: `4/4` PASS (`untampered_engine_and_adapter`, `standalone_cluster_zero_rate_and_determinism`, `standalone_cluster_with_doublets`, `standalone_consensus_contract_and_determinism`).
- `pooled_and_resource_slas`: `6/6` PASS (`74.345s <= 600.0s`, `642.0 MiB <= 3072.0 MiB`, workspace untouched).

---

## 4. Docker Hygiene & Final Verification
- Manual verify image `bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify` was removed via `docker rmi -f` (`DOCKER_CLEAN`).
- Zero provenance/anonymity leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- Native Harbor 0.28.0 jobs verified under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-144-bioinformati-souporcell3-robust-de-{oracle,nop}`.
