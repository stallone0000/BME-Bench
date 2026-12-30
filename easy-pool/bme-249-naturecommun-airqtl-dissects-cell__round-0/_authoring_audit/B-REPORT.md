# Role B Blind Independent Verification Report — `bme-249-naturecommun-airqtl-dissects-cell`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity

All agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/bridge.py`, `environment/kinship.py`, `environment/heritability.py`, `environment/smoke.py`, and `PUBLIC-HANDOFF.md`) were inspected strictly prior to any evaluation of `solution/` or Role A artifacts:

- **Day-1 Anonymity & Zero Provenance Leaks**: Every SHA-256 hash matches `PUBLIC-HANDOFF.md`; regex scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` found zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal storage paths, or mirror URLs.
- **Container & Harbor Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=TORCH_NUM_THREADS=2`, and matches `task.toml` (`cpus=2`, `memory_mb=4096`, `gpus=0`, `verifier.timeout_sec=600.0`).
- **Real-BME-Systems Authenticity**: The task is genuinely coupled to the upstream repeated-observation single-cell cis-eQTL mixed-model kernels (`kinship.eigen` reduced per-donor kinship eigendecomposition and `heritability.prod` Woodbury-identity quadratic projection), enforced via isolated unprivileged two-stage transport in `bridge.py`.
- **Contract Consistency**: `CONTRACT.md` is self-consistent, unambiguous, and specifies exact shapes, dtypes, bounds, isolation rules, and all 10 binary evaluation limits without hidden traps.

---

## 2. Independent Hidden Verifier Design (`tasks/bme-249-naturecommun-airqtl-dissects-cell/tests/`)

The verifier consists of three fresh, self-contained files (`test.sh`, `verify_suite.py`, `hidden_cohorts.py`) designed strictly from `CONTRACT.md` and executed in-container by Harbor 0.28.0:

1. **Fresh Isolated Execution & Anti-Bypass (`integrity_and_anti_bypass`, 8 cases)**:
   - Verifies `/workspace/bridge.py`, `/workspace/kinship.py`, and `/workspace/heritability.py` are regular files (no symlinks).
   - Enforces exact byte-level SHA-256 integrity on `bridge.py` and protected prefixes up to `# --- extension ---` in `kinship.py` and `heritability.py`.
   - Stages only those three files into a read-only (`0555` dir, `0444` files) temporary directory and sets `/tests` to `0700` while running `bridge.evaluate(..., private=True)` (`uid/gid 65534`, `python3 -I -B`), cleaning up via `trap cleanup EXIT`.
   - Directly invokes Stage 2 (`worker('infer', ...)`) on synthetic bridge-computed sufficient statistics without running Stage 1, proving zero hidden cross-stage state/file smuggling.
   - Instruments `bridge.core` to confirm genuine execution through upstream `kinship.eigen` and `heritability.prod`.
2. **Boundary, Degeneracy & Equivariance Checks (`boundary_and_invariance`, 5 cases)**:
   - Minimum dimensions (`D=32, M=36, counts in [2,5]`) with duplicate/collinear SNPs, monomorphic all-0/all-2 SNPs, single-heterozygote SNPs, and strongly negative expression (`y ~ -18`).
   - Maximum donor/count boundary (`D=128, counts up to 32`).
   - Determinism across repeated isolated runs (`max_abs_diff <= 1e-9`).
   - Within-group cell-permutation invariance (`rmse_diff <= 5e-3`).
   - Allele-orientation equivariance (`g -> 2 - g` flips estimated effect signs, enforcing retention of common coded allele orientation).
3. **12 Adversarial Hidden Cohorts Across 6 Distinct Biomedical Regimes (12 regime cases + 10 exact `CONTRACT.md` SLA cases)**:
   - `paired_ld_core` (2 cohorts: `R1_paired_ld_core_a/b`): High-LD (`rho 0.48–0.80`, AR(1) and 2-block LD) multi-causal cis panels with paired donor sharing and common coded alleles (`p in [0.16, 0.84]`).
   - `ancestry_program_confound` (2 cohorts: `R2_ancestry_program_a/b`): 4-cluster admixed population structure (`r_pop=5–6`) coupled with 10–11 trans expression programs tracking ancestry and sampling depth.
   - `imbalanced_asymmetric_recovery` (2 cohorts: `R3_imbalanced_recovery_a/b`): Severe state- and ancestry-correlated cell count imbalance (`2..32` cells/group) and asymmetric state-specific donor variances.
   - `nonlinear_quality_outliers` (2 cohorts: `R4_nonlinear_outliers_a/b`): Strong gene-specific nonlinear cell-quality confounding (`q, q^2, tanh, sin`) with group-shifted quality distributions plus 3.6%–4.2% scattered and whole-cell burst outliers (`±7..15`).
   - `reversal_and_restricted_stress` (2 cohorts: `R5_reversal_stress_a/b`): High shared-donor variance requiring cross-state `K` cancellation and paired-state shrinkage, with enriched 2-causal reversals and state-restricted variants under LD.
   - `heteroskedastic_collinear_shift` (2 cohorts: `R6_het_collinear_a/b`): Wide gene-dependent noise heteroskedasticity, near-collinear SNP pairs, negative expression baselines (`mu ~ -2.5..-3.0`), and combined nuisances.
   - `contract_12cohort_sla` (10 cases): Exact float64 Pool (mean of 12 cohort RMSEs) and Worst (max of 12 cohort RMSEs) against all 10 `CONTRACT.md` limits.
4. **Resource Budget (`resource_budget`, 2 cases)**:
   - Peak RSS `<= 3072 MiB` (`3 GiB`) and total 12-cohort wall-clock runtime `<= 600 s`.

---

## 3. Wrong-Control Discrimination Matrix & Blind Independent Reference

All 5 wrong controls (kept privately in `b-controls/`) and an independent blind reference solver (written purely from `CONTRACT.md` without viewing `solution/`) were executed against the frozen `/tests/test.sh` inside Docker (`--cpus=2`, thread caps = 2):

| Candidate | Description | Reward | Cases Passed | Failed Families / Binding SLA Failures |
|---|---|---:|---:|---|
| Control 1: `1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 8 / 26 | Fails Stage-1/2 execution across all 6 regimes, boundary/invariance, anti-bypass, SLA |
| Control 2: `2_standalone_bypass` | Modified `bridge.py` bypass | **0.0** | 5 / 7 | Immediately rejected by `integrity_and_anti_bypass` (`exact_bytes_bridge.py` SHA-256 mismatch) |
| Control 3: `3_decoupled_static` | Linear quality, group means, top-8 PCA, diagonal static `K=0.25I`, Ridge `infer` | **0.0** | 14 / 37 | Fails **10/10** SLA gates (`shared -11.0%/-12.5%`, `restricted -16.5%/-30.1%`, `reversed -62.6%/-59.6%`, `null -232.2%/-267.8%`, `spurious -304.8%/-368.2%`) and all **6/6** regimes |
| Control 4: `4_strong_competent_lasso_bic` | Full robust Stage 1 (nonlinear quality + Huber + SVD + paired `K` + kinship) + bug-free joint 12D LASSO + BIC + OLS debiasing | **0.0** | 22 / 37 | Fails **3/10** SLA gates (`shared worst 0.1616 > 0.1550 [-4.3%]`, `spurious pool 0.0342 > 0.0257 [-33.1%]`, `spurious worst 0.0405 > 0.0330 [-22.8%]`) and **all 6/6** hidden regimes |
| Control 5: `5_strong_competent_unstructured_eb` | Full robust Stage 1 + bug-free joint 12D unstructured spike-and-slab EB (no paired-state `{shared, restricted, reversed}` coupling) | **0.0** | 20 / 37 | Fails **4/10** SLA gates (`shared -76.7%/-75.3%`, `reversed -103.2%/-92.0%`), Stage-2 isolation, and **all 6/6** hidden regimes |
| Blind Reference: `6_blind_independent_solver` | Independent Stage 1 + exact 0/1/2-var paired-state BMA written solely from `CONTRACT.md` | **1.0** | 37 / 37 | Passes all 9 families (`12.09s`, `151.3 MiB` RSS; headroom `+27.6%` to `+64.5%`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively via `harbor run -e docker`:

- **Harbor `oracle`**: `reward.txt = 1.0`, **37 / 37** checks passed, **0** Harbor exceptions, full verifier wall-clock **20.64 s** (12 cohorts: **14.03 s**; `verifier.timeout_sec = 600.0` is **29.1×** oracle verify time), peak RSS **153.5 MiB** (`<= 3072 MiB`).
  - Determinism: `max_abs_diff = 0.000e+00`
  - Within-group cell permutation invariance: `rmse_diff = 7.151e-16`
  - Allele orientation equivariance: `flip_err = 0.0000` vs `same_sign_err = 0.6514`
- **Harbor `nop`**: `reward.txt = 0.0`, **8 / 26** checks passed (18 failed), **0** Harbor exceptions, verifier wall-clock **4.79 s**.

### Oracle vs Strong Competent Baselines vs `CONTRACT.md` Thresholds

| Metric (12-cohort float64) | `CONTRACT.md` Limit | Harbor `oracle` | Oracle Headroom | Control 4 (`lasso_bic`) | Control 5 (`unstruct_eb`) |
|---|---:|---:|---:|---:|---:|
| Shared nonzero — Pool | 0.1360 | **0.1008** | **+25.9%** | 0.1339 (+1.5%) | 0.2403 (-76.7%) |
| Shared nonzero — Worst | 0.1550 | **0.1192** | **+23.1%** | **0.1616 (-4.3%)** | **0.2718 (-75.3%)** |
| Restricted — Pool | 0.1100 | **0.0787** | **+28.4%** | 0.0671 (+39.0%) | 0.0874 (+20.6%) |
| Restricted — Worst | 0.1240 | **0.0953** | **+23.2%** | 0.0787 (+36.5%) | 0.1005 (+18.9%) |
| Reversed — Pool | 0.0910 | **0.0732** | **+19.5%** | 0.0884 (+2.9%) | **0.1849 (-103.2%)** |
| Reversed — Worst | 0.1120 | **0.0890** | **+20.5%** | 0.1030 (+8.1%) | **0.2151 (-92.0%)** |
| Null in both states — Pool | 0.0284 | **0.0176** | **+38.2%** | 0.0233 (+18.1%) | 0.0078 (+72.5%) |
| Null in both states — Worst | 0.0340 | **0.0205** | **+39.7%** | 0.0263 (+22.6%) | 0.0115 (+66.1%) |
| Spurious state diff — Pool | 0.0257 | **0.0139** | **+45.7%** | **0.0342 (-33.1%)** | 0.0225 (+12.5%) |
| Spurious state diff — Worst | 0.0330 | **0.0224** | **+32.1%** | **0.0405 (-22.8%)** | 0.0304 (+7.8%) |

Every one of the 10 continuous SLAs achieves **`>= 19.5%` oracle headroom** (`19.5%–28.4%` on the binding non-null axes), all 5 independent wrong controls score `0.0`, and Docker images/containers are clean. Status: **`ready_for_c`**.
