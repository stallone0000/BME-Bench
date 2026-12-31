# Role B Blind Independent Grader & Adversarial Verification Report

- **Task ID**: `bme-249-naturecommun-airqtl-dissects-cell`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only, `cpus=2`, `gpus=0`, `memory_mb=4096`)
- **Status**: `ready_for_c`
- **Verifier Files**:
  - `tasks/bme-249-naturecommun-airqtl-dissects-cell/tests/test.sh` (`sha256: 21c226b83244781c0b033339212feea8b2554c9fad27624f8f8a8809c871c121`)
  - `tasks/bme-249-naturecommun-airqtl-dissects-cell/tests/verify.py` (`sha256: 0f1efef87a675db88762277b42a2cb9a09f36d7fc66be4630423fc5892ab1cfe`)

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Strict Blind Independence**: Designed and implemented `tests/test.sh` and `tests/verify.py` exclusively from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to inspecting `solution/` or any prior authoring/round reports.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper titles, authors, venues, DOIs, arXiv IDs, repository names/URLs, local usernames, hostnames, internal paths, and mirrors. Zero leaks found (`ANONYMITY_CHECK_CLEAN`).
3. **Container & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps the default root user (required by Harbor Codex), pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and preserves all public file SHA-256 digests listed in `PUBLIC-HANDOFF.md`.
4. **Real-BME-Systems Authenticity**: Verified that the task genuinely exercises the upstream repeated-observation single-cell eQTL mixed-model kernels (`kinship.eigen` count-scaled reduced kinship SVD and `heritability.prod` Woodbury precision product) through the fixed `bridge.py` driver, requiring end-to-end sample-sheet permutation reconciliation, robust nonlinear technical quality denoising, broad expression program removal, paired heteroscedastic donor covariance modeling, and bivariate multi-variant sparse cis-eQTL inference.

---

## 2. Independent Adversarial Hidden Verifier Architecture

The verifier runs inside the Harbor `main` container with no separate `tests/Dockerfile`, zero internet access, a 580s outer watchdog in `test.sh`, and `trap cleanup EXIT` for temporary staging cleanup.

- **Anti-Bypass & Staging Isolation (`integrity_and_staging`)**:
  - Verifies `/workspace/bridge.py`, `/workspace/kinship.py`, and `/workspace/heritability.py` are regular files (no symlinks).
  - Enforces exact SHA-256 on `/workspace/bridge.py` and exact protected prefix bytes up to `# --- extension ---\n` on `kinship.py` and `heritability.py`.
  - Stages only the three files into a fresh read-only directory (`0o555` dir, `0o444` files), restricts `/tests` (`0o700`) from unprivileged workers (`uid=65534`, `gid=65534`), and executes `bridge.py` with `private=True` (`python3 -I -B`).
  - Instruments `bridge.core` and `bridge.worker` in the verifier parent process to confirm `kinship.eigen` and `heritability.prod` are each invoked **exactly once** per `evaluate()` call, while validating all output shapes, dtypes, finiteness, symmetry (`<= 1e-9`), lower-triangle `eigvalsh(k, UPLO='L') in [1e-5, 50]`, and magnitude bounds (`|z| <= 100`, `|c| <= 100`, `|beta| <= 1.5`).
- **Ten Hidden Test Families (`52` Total Mandatory Checks)**:
  1. `integrity_and_staging` (1 check): protected bytes, regular files, read-only staging, upstream kernel execution.
  2. `interface_and_boundary_probes` (4 checks):
     - `probe_small_negative`: $D=32, M=36$, counts in `[2, 6]`, negative log expression.
     - `probe_upper_dims`: $D=128, M=64$, counts including `2` and `32`.
     - `probe_degenerate_dosage`: constant (`0, 1, 2`), exact duplicate, complementary collinear (`2 - g`), and rare singleton/doubleton dosages.
     - `probe_stage2_isolated`: direct isolated `worker('infer', ...)` invocation on valid projected statistics including rank-deficient `gram` and zero-response gene, plus repeatability check.
  3. `invariance_and_equivariance` (3 checks):
     - `probe_determinism`: repeated run max abs effect change `<= 1e-9`.
     - `probe_cell_permutation`: within-group cell + quality reordering effect RMS `<= 0.005`.
     - `probe_allele_flip`: simultaneous $g \to 2 - g$ recoding sum RMS over true nonzero entries `<= 0.005`.
  4. `regime_1_strong_linkage` (6 checks, 4 cohorts, $M=2560, D \in \{96, 98, 102, 104\}$): high within-panel AR(1) LD ($\rho \in [0.74, 0.89]$ with mixed signs).
  5. `regime_2_population_structure` (6 checks, 4 cohorts): 4-axis ancestry structure strongly shifting allele frequencies across panels and driving broad expression programs.
  6. `regime_3_asymmetric_recovery` (6 checks, 4 cohorts): strongly asymmetric cell recovery between states (low state `[2, 18]` vs high state `[5, 32]`, alternating) coupled to depth programs and quality shifts.
  7. `regime_4_shifting_quality` (6 checks, 4 cohorts): strong 4-term smooth nonlinear gene- and state-dependent quality curves with depth- and state-shifting quality distributions.
  8. `regime_5_correlated_manifest` (6 checks, 4 cohorts): ~46% shared identical manifest derangements across both states plus ~28% extra swaps in the worse state (~54% / ~26% retained), defeating cross-state-only reconciliation.
  9. `regime_6_variable_precision` (6 checks, 4 cohorts): 26% of libraries with $2.15\times\text{–}2.95\times$ inflated cell noise SD, elevated whole-cell (`4.2%`, capped `< n_h/2`) and entrywise (`1.7%`) bursts, and ~52–58% / ~20–24% label retention.
  10. `pooled_accuracy_and_resources` (8 checks): all 6 pooled arithmetic means vs Pool limits, total wall time `<= 400.0s`, and peak RSS `max(verifier, child) <= 384.0 MiB`.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Verified via native `harbor run -e docker` on the frozen `tests/` directory (`0` exceptions in both runs):

- **`nop`**: `reward.txt = 0.0` (`3/52` passed, `49/52` failed, `wall_sec = 1.983s`, `peak_rss_mib = 65.12 MiB`, `0` Harbor exceptions).
- **`oracle`**: `reward.txt = 1.0` (`52/52` passed, `0/52` failed, `wall_sec = 183.271s` under shared-host load avg ~42 [unloaded ~85–117s], `verifier_rss_mib = 270.44 MiB`, `child_rss_mib = 244.95 MiB`, `peak_rss_mib = 270.44 MiB <= 384.0 MiB` [29.6% RSS headroom], `0` Harbor exceptions).

### Oracle Accuracy & Headroom Table (Frozen Verifier)

| Metric | Oracle Pool | Pool Limit | Pool Headroom | Oracle Worst | Worst Limit | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Aligned location | `0.28570` | `0.3370` | **15.2%** | `0.34923` | `0.4340` | **19.5%** |
| Shared nonzero | `0.09084` | `0.1180` | **23.0%** | `0.09568` | `0.1270` | **24.7%** |
| Restricted to one state | `0.06370` | `0.0830` | **23.3%** | `0.06744` | `0.0940` | **28.3%** |
| Reversed | `0.05056` | `0.0645` | **21.6%** | `0.05479` | `0.0700` | **21.7%** |
| Null in both states | `0.01589` | `0.0195` | **18.5%** | `0.01681` | `0.0240` | **30.0%** |
| Spurious state difference | `0.00904` | `0.0122` | **25.9%** | `0.01023` | `0.0161` | **36.5%** |

All 12 continuous accuracy SLAs have strictly `>= 15.2%` fair oracle headroom, squarely in the `15%–24%` sweet spot on the binding axes (`15.2%–25.9%` Pool).

### Oracle Per-Regime Breakdown

| Regime | Location | Shared | Restricted | Reversed | Null | Spurious Diff |
|---|---:|---:|---:|---:|---:|---:|
| `strong_linkage` | `0.2642` | `0.0957` | `0.0674` | `0.0487` | `0.0168` | `0.0089` |
| `population_structure` | `0.2661` | `0.0894` | `0.0597` | `0.0443` | `0.0162` | `0.0080` |
| `asymmetric_recovery` | `0.3178` | `0.0933` | `0.0660` | `0.0548` | `0.0155` | `0.0100` |
| `shifting_quality` | `0.2611` | `0.0875` | `0.0625` | `0.0480` | `0.0153` | `0.0086` |
| `correlated_manifest` | `0.2557` | `0.0862` | `0.0593` | `0.0542` | `0.0158` | `0.0084` |
| `variable_precision` | `0.3492` | `0.0929` | `0.0671` | `0.0534` | `0.0157` | `0.0102` |

---

## 4. Discrimination Matrix: Seven Independent Wrong Controls

All 7 wrong controls were executed in isolated Docker containers (`--cpus=2`, 4096 MiB RAM, 2 BLAS threads) against the exact frozen `tests/test.sh` + `tests/verify.py` (scripts and JSON logs archived privately under `authoring/bme-249-naturecommun-airqtl-dissects-cell/b-controls-v2/`). **All 7 wrong controls scored `0.0`.**

| # | Control | Description | Reward | Pass / Total | Failed Families | Key Failing Metrics (Pool / Worst) |
|---|---|---|---:|---:|---:|---|
| 1 | `1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `3 / 52` | `9` | All probes & all 6 regimes |
| 2 | `2_standalone_bypass` | Tampered `bridge.py` bypassing protected checksum / engine | `0.0` | `0 / 1` | `1` | Rejected immediately at `integrity_and_staging` |
| 3 | `3_decoupled_static` | Unaligned raw means, `c=0`, `k=I`, Ridge regression | `0.0` | `10 / 52` | `7` | All 6 metrics fail in all 6 regimes (`loc=1.564`, `shared=0.355`, `null=0.242`, `spur=0.301`) |
| 4 | `4_strong_competent_per_state_bma` | Full Stage-1 (Huber + nonlinear quality + joint alignment + 14 PCs + paired `k`) + per-state 0/1/2-var BMA | `0.0` | `24 / 52` | `7` | Passes `loc=0.325` & `null=0.0086`, fails 4 axes across all 6 regimes (`shared=0.290`, `rest=0.114`, `rev=0.161`, `spur=0.0291`) |
| 5 | `5_strong_competent_indep_align_biv_bma` | Independent per-state cis alignment + median + `k=0.5I` + full bivariate 0/1/2-var BMA | `0.0` | `19 / 52` | `7` | Passes `null=0.0157`, fails 5 axes across all 6 regimes (`loc=1.040`, `shared=0.228`, `rest=0.189`, `rev=0.223`, `spur=0.0322`) |
| 6 | `6_r0_sol62m_winner` | Archived Round-0 (`sol62m`) winning strategy | `0.0` | `19 / 52` | `7` | Fails 5 axes across all 6 regimes (`loc=1.500`, `shared=0.366`, `rest=0.262`, `rev=0.354`, `spur=0.0176`) |
| 7 | `7_strong_competent_joint_align_homosced_k_biv_bma` | Strong Stage-1 (Huber + quality + joint alignment + 14 PCs + homoscedastic paired `k`) + full bivariate 0/1/2-var BMA | `0.0` | `48 / 52` | `3` | Fails `asymmetric_recovery` `rest=0.0946` (>0.094), `variable_precision` `rest=0.1013` (>0.094) & `rev=0.0724` (>0.070), `pool_restricted=0.0884` (>0.083) |

All temporary Docker images (`bmebench-b-bme-249-naturecommun-airqtl-dissects-cell:verify`) and containers were removed cleanly. The task is ready for Role C sign-off.
