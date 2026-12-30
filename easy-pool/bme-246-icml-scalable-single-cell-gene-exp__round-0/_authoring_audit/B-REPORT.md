# BME-Bench Role B Blind Independent Grader Report (`bme-246-icml-scalable-single-cell-gene-exp`)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, calibrated, and validated the complete hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/verifier_workloads.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`, `A-REPORT.md`, or prior `tests/`.
- **Public Manifest & Day-1 Anonymity**: All 10 public files match `PUBLIC-HANDOFF.md` SHA-256 hashes bit-for-bit. Case-insensitive leak scan found zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & Harbor Hygiene**: `environment/Dockerfile` uses the authorized `bmebench-base-compbio-gpu:arm64` base image, retains default `root` user (Harbor Codex compatible), and sets 2-thread CPU hygiene env vars.
- **Real-BME-Systems Authenticity**: Verified authentic computational systems biology inverse problem tightly coupled to the upstream `Decoder` (`CrossAttentionBlock`, `CrossAttention`, `MLP`) and `NegativeBinomialTransformerLayer` count head (`nnets.py`, `layers.py`, `counts.py`, `panel.py`). Requires joint Bayesian/EM inverse inference across crossing 3-channel tissue/collection topologies, unknown multiplicative gene capture efficiencies with noisy Poisson spike-in calibration, extracellular RNA mimicking cellular expression programs, and sharp biological boundary preservation.
- **Contract Consistency**: `CONTRACT.md` is complete, self-consistent, and unambiguous on tensor dtypes/shapes, measurement model, invariance tolerance (`1e-6`), exact 12-regime × 9-field scoring rules, and pooled/per-regime ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
Files placed in `tasks/bme-246-icml-scalable-single-cell-gene-exp/tests/` (no `tests/Dockerfile`; Harbor 0.28.0 mounts `/tests/` into `main` container and executes `/tests/test.sh`):
- `test.sh` (`chmod +x`): sets 2-thread CPU limits + `CUDA_VISIBLE_DEVICES=""`, `trap cleanup EXIT`, invokes `/tests/run_verifier.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 32/32 pass, else `0.0`).
- `run_verifier.py`: isolated fresh evaluation harness covering **7 distinct hidden families (32 mandatory cases)**:
  1. **`F1_integrity_and_antibypass` (5 cases)**:
     - `frozen_files_unchanged`: SHA-256 check of `counts.py`, `layers.py`, `panel.py`, `smoke.py`, `CONTRACT.md`, `LICENSE.md`.
     - `nnets_prefix_preserved`: byte-for-byte SHA-256 check of the first 1,825 bytes of `nnets.py` up to `    def reconstruct(`.
     - `forward_execution_and_immutability`: wraps `Decoder.forward` and `NegativeBinomialTransformerLayer.forward` to verify actual execution covering all 15 supplied latent exemplars and all 96 gene IDs, plus zero mutation of input tensors or model weights.
     - `causal_latent_swap_antibypass`: swaps lineage 0 (`rows 0:3`) and lineage 1 (`rows 3:6`) in `latent` and verifies `weights` swaps columns `0:3` and `3:6` while remaining sensitive (`diff_vs_unswapped >= 0.15`), proving the solver genuinely relies on the supplied frozen neural decoder rather than re-instantiating `checkpoint(seed)` or ignoring `latent`.
     - `no_cross_call_state`: evaluates call A → call B → call A and verifies call A outputs match within `1e-6`.
  2. **`F2_determinism_and_gene_invariance` (3 cases)**:
     - `determinism_repeated_calls`: exact repeatability within `1e-6` on both `weights` and `fraction`.
     - `gene_permutation_invariance_1` & `gene_permutation_invariance_2`: two independent random permutations of `genes`, `counts` columns, `ambient`, and `spike` across different seeds/masking patterns (`max_abs_diff <= 1e-6`).
  3. **`F3_contract_boundary_and_scale` (5 cases)**:
     - `min_track_length_L2` (`B=64, L=2, N=128`),
     - `extreme_sparse_masking_1_unmeasured` (1 unmeasured gene + zero spike entries),
     - `extreme_heavy_masking_64_unmeasured` (64 unmeasured genes + zero spike entries),
     - `extreme_ambient_zero_counts_cell` (very low depth producing all-zero count cells + zero ambient entries + zero spikes),
     - `max_scale_N12288_L128_memory` (full `CONTRACT.md` envelope `N=12288, B=96, L=128`, verifying `VmHWM <= 3072 MiB`).
  4. **`F4_spatial_and_ambient_regimes` (4 regimes × 9 fields = 36 fields)**:
     - `R01_long_plateau_sparse` (long persistent plateaus, sparse/moderate depth),
     - `R04_extreme_multi_depth` (10× multi-depth heterogeneity `22..235` within one field),
     - `R09_active_dominant_jumps` (active-dominated tissue + abrupt high-contrast ambient steps `jump_f=0.17`),
     - `R11_long_tracks_drift` (`L=128` long tracks + slow ambient drift + jumps + single-state mimicry).
  5. **`F5_mimicry_and_skew_regimes` (4 regimes × 9 fields = 36 fields)**:
     - `R02_strong_active_mimic` (extracellular RNA mimics active response program),
     - `R03_strong_lineage_mimic` (extracellular RNA mimics lineage program),
     - `R08_skewed_rare_active` (strongly skewed lineages + rare bursty active responses + asymmetric return + active mimicry),
     - `R12_multi_stress` (combined strong capture bias + low exposure `1.5` + active mimicry + skew + multi-depth + abrupt ambient).
  6. **`F6_bias_masking_and_boundary_regimes` (4 regimes × 9 fields = 36 fields)**:
     - `R05_severe_bias_low_exp` (`eff_sd=0.95`, ultra-low `exposure=0.8`, forcing joint Poisson+NB efficiency estimation),
     - `R06_heavy_masking` (`46%` unmeasured genes),
     - `R07_rapid_islands` (short lineage/response islands `stay=0.76/0.80` + cyclic lineage adjacency, punishing fixed high stickiness),
     - `R10_short_tracks` (`L=8` short open tracks with frequent track limits).
  7. **`F7_pooled_sla_and_resources` (7 cases)**:
     - All 6 exact `CONTRACT.md` pooled ceilings averaged across the 12 regimes (108 fields total) plus `resource_budget_and_cpu_only` (`peak_rss <= 3072 MiB`, `gpu_used == False`).

---

## 3. Wrong-Control Discrimination Matrix & Blind Reference Verification

All controls were run privately in `authoring/bme-246-icml-scalable-single-cell-gene-exp/b-controls/` against the frozen `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread limits):

| Control | Description | Reward | Pass / Total | Failed Families | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `01_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 2 / 32 | 7 / 7 | Fails `forward_execution` and all downstream checks |
| `02_standalone_bypass` | Compilable bypass ignoring `Decoder.forward` & `head.forward` | **0.0** | 12 / 32 | 5 / 7 | Caught by `F1` (`forward_execution` + `causal_latent_swap`) + fails all 12 regimes & all 6 pooled SLAs |
| `03_decoupled_static` | Exact per-cell NB+ambient marginalization (ignores 3-channel `paths`) | **0.0** | 14 / 32 | 4 / 7 | Fails all 12 regimes (`F4/F5/F6`) and all 6 pooled SLAs (`F7`) |
| `04_strong_competent_v2` | EB spike efficiency + exact 1D HMM on Ch2 + Baum-Welch EM 1D HMMs on Ch0/Ch1 (2-step decoupled) | **0.0** | 19 / 32 | 4 / 7 | Fails 7 regimes (`R01, R05, R06, R07, R08, R10, R12`) + all 6 pooled SLAs (`F4/F5/F6/F7`) |
| `05_strong_competent_v3` | Joint NB+spike MoM efficiency + exact 1D HMMs on Ch0/Ch1/Ch2 with fixed stickiness `0.90` (2-step decoupled) | **0.0** | 30 / 32 | 2 / 7 | Fails `F6/R05_severe_bias_low_exp` and `F7/pooled_resting` (`0.019635 > 0.0194`, `-1.2%`) |
| `06_blind_ref_coupled` | Independent blind 3-channel coupled BP + EM + Poisson-NB Newton solver (written strictly from `CONTRACT.md`) | **1.0** | 32 / 32 | 0 / 7 | Passes 32/32 (`elapsed=141.5s`, `peak_rss=805.4 MiB`, binding headroom `+20.1%`–`+21.6%`) |

All **5** wrong controls score `0.0` (exceeding the `>= 4` wrong-control requirement), including two genuinely strong competent baselines (`v2` and `v3`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively with `harbor run -e docker`:
- **`oracle`**: `reward.txt == 1.0`, `0` exceptions, **32/32 passed**, `oracle_verify_sec = 12.017s` (total Harbor job wall time `34s`), `peak_rss = 671.88 MiB` (`<= 3072 MiB`), `timeout_sec = 600.0s` (**49.9×** `oracle_verify_sec`, well above `>= 4×`).
- **`nop`**: `reward.txt == 0.0`, `0` exceptions, **2/32 passed (30 failed)**, `verify_sec = 0.019s` (total Harbor job wall time `16s`).

### Oracle vs Pooled & Per-Regime Ceilings (108 Graded Fields)

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Regime Ceiling | Min Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Lineage (`A`) | `0.014030` | `0.0218` | **+35.6%** | `0.026677` (`R07`) | `0.0308` | **+13.4%** |
| Active (`R`, r∈{1,2}) | `0.013679` | `0.0235` | **+41.8%** | `0.017891` (`R12`) | `0.0311` | **+42.5%** |
| Resting (`R`, r=0) | `0.015354` | `0.0194` | **+20.9%** | `0.023396` (`R07`) | `0.0295` | **+20.7%** |
| Ambient (RMSE) | `0.069677` | `0.0935` | **+25.5%** | `0.095234` (`R09`) | `0.1120` | **+15.0%** |
| Reconstruction (`J`) | `21.532` | `35.1` | **+38.7%** | `38.281` (`R07`) | `51.8` | **+26.1%** |
| Boundary (`J` on bnd) | `69.049` | `88.4` | **+21.9%** | `88.333` (`R01`) | `106.0` | **+16.7%** |

### Oracle Per-Regime Breakdown

| Regime | Family | Lineage | Active | Resting | Ambient | Recon | Boundary |
|---|---|---:|---:|---:|---:|---:|---:|
| `R01_long_plateau_sparse` | F4 | 0.0100 | 0.0116 | 0.0171 | 0.0633 | 17.36 | 88.33 |
| `R04_extreme_multi_depth` | F4 | 0.0123 | 0.0114 | 0.0198 | 0.0675 | 20.58 | 78.63 |
| `R09_active_dominant_jumps` | F4 | 0.0087 | 0.0113 | 0.0150 | 0.0952 | 17.04 | 53.46 |
| `R11_long_tracks_drift` | F4 | 0.0119 | 0.0116 | 0.0155 | 0.0646 | 19.41 | 77.09 |
| `R02_strong_active_mimic` | F5 | 0.0126 | 0.0143 | 0.0076 | 0.0606 | 21.14 | 73.49 |
| `R03_strong_lineage_mimic` | F5 | 0.0130 | 0.0101 | 0.0132 | 0.0612 | 15.01 | 54.98 |
| `R08_skewed_rare_active` | F5 | 0.0127 | 0.0168 | 0.0078 | 0.0553 | 18.76 | 66.22 |
| `R12_multi_stress` | F5 | 0.0105 | 0.0179 | 0.0120 | 0.0744 | 19.51 | 69.01 |
| `R05_severe_bias_low_exp` | F6 | 0.0128 | 0.0154 | 0.0210 | 0.0682 | 21.38 | 70.88 |
| `R06_heavy_masking` | F6 | 0.0148 | 0.0109 | 0.0148 | 0.0647 | 20.77 | 82.19 |
| `R07_rapid_islands` | F6 | 0.0267 | 0.0175 | 0.0234 | 0.0816 | 38.28 | 54.01 |
| `R10_short_tracks` | F6 | 0.0224 | 0.0155 | 0.0170 | 0.0796 | 29.14 | 60.31 |

## 5. Verdict
`ready_for_c` — Zero defects found. Independent blind verifier passes both our blind reference solver and Harbor `oracle` (`1.0`, 32/32, `>= 20.9%` pooled headroom, `12.0s` verify time, `671.9 MiB` peak RSS) while rejecting Harbor `nop` (`0.0`) and all 5 wrong controls (`0.0`). Temporary verification image `bmebench-b-bme-246-icml-scalable-single-cell-gene-exp:verify` removed and zero orphaned containers remain.
