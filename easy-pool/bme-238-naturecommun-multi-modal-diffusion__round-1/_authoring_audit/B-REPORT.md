# Role B Blind Independent Verification Report — `bme-238-naturecommun-multi-modal-diffusion` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or writing any hidden verifier code, only agent-visible files were inspected (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`). `solution/` was never read.

- **Public Handoff Integrity**: All 8 SHA-256 hashes in `PUBLIC-HANDOFF.md` matched the workspace files byte-for-byte.
- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or our newly authored `tests/{cohorts.py,grade.py,test.sh}`. The bundled upstream `tests/LICENSE` was preserved intact.
- **Container & Base Image**: `environment/Dockerfile` uses the authorized `bmebench-base-compbio-gpu:arm64` base image and retains the default root user required by Harbor.
- **Real-BME-Systems Authenticity**: The task operates directly on frozen upstream single-cell multi-modal diffusion operators (`backbone.GaussianDiffusion`, `backbone.CrossAttentionBlock_cell`, `backbone.Decoder`), requiring a single committed shared sparse bipartite graph (`W` of shape `(2, 24, 24)`, exact support `192`, min degree `>= 4`, row/col stochasticity `<= 1e-9`) that simultaneously preserves multi-level (`T=5`), bidirectional (`RNA<->ATAC`), 3-lane counterfactual replay trajectories (`J`, `F_R`, `F_A`) under nonlinear feedback (`1.15 * tanh(...)`), exact own-input local diagonal sensitivities (`DR`, `DA`), counterfactual intervention contrasts, and held-out nonlinear decoded gene/peak assay profiles.
- **Contract Audit**: `CONTRACT.md` is internally consistent, unambiguous, and mathematically complete with zero undocumented tie-breaks or hidden traps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The verifier runs natively inside the Harbor 0.28.0 main container (`/tests/test.sh` -> `/tests/grade.py` + `/tests/cohorts.py`) offline under `torch.no_grad()`, 2 concurrent `"spawn"` workers with 1 Torch thread each, and cleans up temporary directories via `trap cleanup EXIT`.

### Eight Hidden Test Families (34 Mandatory Checks)

1. **`integrity_antibypass` (5 checks)**:
   - Exact SHA-256 verification of `/workspace/backbone.py` (`badf85bb1d0389fc21c2b3e4b9354fb86b7d61e4635a38ba458ee3be00ee258e`).
   - Clean module import of `diffusion.Profile` and `cell.Cell`.
   - Subclassing and intact inherited operators (`Profile.q_sample is GaussianDiffusion.q_sample`, `Cell._forward is CrossAttentionBlock_cell._forward`).
   - `Profile.path` exactness (`<= 1e-12`) across 4 probes (including constant/zero vectors and full `[999..0]` schedules).
   - Live-parameter tracking anti-bypass check mutating all `q/k/v/trans` weights and signs on an existing `Cell` instance.
2. **`planning_interface` (8 checks)**:
   - Centered planning probes for `(T, N, degree)` in `(2, 8, 3)`, `(3, 12, 5)`, and `(5, 24, 8)` covering standard inputs, exact ties, near-zero variance (`1e-10`), all-zero rows, boundary couplings (`|cR|, |cA| in {0.15, 0.45}`), sign flips, input/parameter immutability, and all `W` structural/support/stochastic invariants (including `min_deg >= 4` for `N > 8`, waived for `N = 8`).
3. **`execution_jacobian` (4 checks)**:
   - Execution probes (`B in {2, 3, 5}`) using independently constructed feasible masks (`(8, 3)`, `(12, 4)`, `(24, 8)`) on non-centered high-variance states, verifying exact match against independent sparse reconstruction (`<= 1e-8`), central finite-difference verification of `DR` and `DA` (`h = 1e-6`, `<= 1e-7`), batch independence, permutation equivariance, and projection sign flips.
4. **`determinism_statelessness` (2 checks)**:
   - Bit-for-bit identical `W` and `(R, A, DR, DA)` across fresh instances interleaved with an unrelated cell, and bit-for-bit agreement across both concurrent worker processes.
5. **`fidelity_response_sensitivity` (9 checks)**:
   - All 12 independent hidden cohorts x 64 paired single-cell RNA+ATAC cells = **768 cells** (`3,840` `block.sparse` calls validated `<= 1e-8`, all feedback and scoring driven by independent reconstruction from `W` against frozen `CrossAttentionBlock_cell._forward` dense replay).
   - Pooled and worst-cohort SLAs for `rna_response`, `atac_response`, `rna_sensitivity`, and `atac_sensitivity`.
6. **`fidelity_conditional_contrast` (2 checks)**:
   - Pooled (`<= 0.0186`) and worst-cohort (`<= 0.0325`) SLAs on combined intervention contrasts `e[R, F_A, t] - e[R, J, t]` and `e[A, F_R, t] - e[A, J, t]` at `t = 3, 4` divided by `0.8`.
7. **`fidelity_decoded_assay` (2 checks)**:
   - Held-out tied linear diagnostic heads (`144` genes, `288` peaks) evaluated via frozen `backbone.Decoder.decode` at `t = 3, 4` across all 3 lanes, verifying finite nonnegative RNA means summing to library size `s` within `1e-7`, peak probabilities in `[0, 1]`, and pooled (`<= 0.00267`) / worst-cohort (`<= 0.00456`) combined Hellinger-squared + peak-MSE SLAs.
8. **`resource_budget` (2 checks)**:
   - Peak RSS measured as `parent_VmHWM + 2 * max(worker_VmHWM) < 2048.0 MiB` and zero extra child processes spawned by candidate code.

### 12 Independent Hidden Biomedical Cohorts (768 Cells)

| # | Cohort | Biomedical / Physical Regime | Schedule | `|cR|, |cA|` |
|---|---|---|---|---|
| 1 | `C01_balanced_multiome` | Moderate depth (~500 UMI), balanced chromatin, 3 states | `[840, 620, 410, 190, 20]` | `[0.22, 0.34]` |
| 2 | `C02_shallow_rna_dropout` | Low depth (~65 UMI), high NB overdispersion (`phi=1.8`) | `[780, 560, 350, 160, 18]` | `[0.24, 0.38]` |
| 3 | `C03_deep_rna_sharp` | Deep sequencing (~3200 UMI), low dispersion, sharp factors | `[890, 660, 420, 170, 12]` | `[0.28, 0.42]` |
| 4 | `C04_closed_chromatin` | Sparse closed chromatin (peak bias `-1.35`) | `[810, 580, 340, 145, 22]` | `[0.25, 0.39]` |
| 5 | `C05_open_chromatin` | Hyper-accessible chromatin (peak bias `+1.15`) | `[860, 600, 360, 135, 10]` | `[0.26, 0.41]` |
| 6 | `C06_rare_outlier_mixture` | Imbalanced 4-state mixture (`58/22/12/8%`) + pathway outliers | `[875, 640, 385, 175, 15]` | `[0.32, 0.44]` |
| 7 | `C07_weak_cross_signal` | Weak cross-modal latent coupling (`alpha=0.22`) | `[790, 540, 315, 125, 9]` | `[0.20, 0.36]` |
| 8 | `C08_strong_coregulation` | Strong enhancer-gene co-regulation (`alpha=0.92`) | `[910, 670, 415, 185, 24]` | `[0.35, 0.45]` |
| 9 | `C09_late_low_noise` | Low-noise late schedule with compounding feedback | `[310, 205, 115, 45, 4]` | `[0.32, 0.45]` |
| 10 | `C10_early_high_noise_drop` | High early noise with steep late signal drop | `[985, 880, 720, 360, 35]` | `[0.30, 0.44]` |
| 11 | `C11_asymmetric_coupling` | Strongly asymmetric `|cR| vs |cA|` (`[0.40,0.45]` vs `[0.15,0.20]`) | `[835, 605, 365, 155, 14]` | `[0.15, 0.45]` |
| 12 | `C12_high_coupling_sign_stress` | High bidirectional coupling cycling all 16 sign combos | `[925, 665, 395, 150, 6]` | `[0.41, 0.45]` |

---

## 3. Discrimination Matrix (6 Wrong Controls + Harbor Double Baseline)

All private control scripts live under `authoring/bme-238-naturecommun-multi-modal-diffusion/b-controls/r1_controls/`. Every wrong control—including the archived Round 0 winning solver (`gpt-6.2-sol medium`, 41 turns, C++ Eigen) and a trajectory-upgraded C++ strong competent baseline—scores `0.0`.

| Candidate | Pass / 34 | Reward | `rna_resp` (<=0.0108 / 0.0179) | `atac_resp` (<=0.0109 / 0.0182) | `rna_sens` (<=0.0418 / 0.0688) | `atac_sens` (<=0.0416 / 0.0686) | `cond_contrast` (<=0.0186 / 0.0325) | `assay_error` (<=0.00267 / 0.00456) | Time (s) |
|---|---:|---:|---|---|---|---|---|---|---:|
| **Harbor `oracle`** | **34 / 34** | **1.0** | **0.00780 / 0.01054** | **0.00781 / 0.01035** | **0.02979 / 0.03919** | **0.02978 / 0.03801** | **0.01242 / 0.01650** | **0.00195 / 0.00263** | **50.04** |
| **Harbor `nop`** | 14 / 34 | **0.0** | inf / inf | inf / inf | inf / inf | inf / inf | inf / inf | inf / inf | 0.77 |
| **Control 1 (`ctrl1_nop`)** | 14 / 34 | **0.0** | inf / inf | inf / inf | inf / inf | inf / inf | inf / inf | inf / inf | 0.80 |
| **Control 2 (`ctrl2_bypass`)** | 16 / 34 | **0.0** | inf / inf (live param bypass caught) | inf / inf | inf / inf | inf / inf | inf / inf | inf / inf | 0.82 |
| **Control 3 (`ctrl3_decoupled_topk`)** | 21 / 34 | **0.0** | 1.10553 / 1.33630 | 1.11333 / 1.34353 | 0.80016 / 0.87441 | 0.81957 / 0.92606 | 0.83815 / 1.15965 | 0.23556 / 0.29498 | 2.13 |
| **Control 4 (`ctrl4_strong_competent`)** | 22 / 34 | **0.0** | 0.11706 / 0.15038 | 0.11952 / 0.15843 | 0.23325 / 0.27618 | 0.23876 / 0.28167 | 0.17157 / 0.21136 | 0.03000 / 0.03911 | 10.48 |
| **Control 5 (`ctrl5_r0_winner` archived R0 solver)** | 21 / 34 | **0.0** | 0.04201 / 0.05287 | 0.04157 / 0.05292 | 0.09210 / 0.11548 | 0.09350 / 0.11987 | 0.09063 / 0.11369 | 0.01336 / 0.01641 | 64.90 |
| **Control 6 (`ctrl6_a_strong_competent`)** | 26 / 34 | **0.0** | **0.01232 (FAIL)** / 0.01666 | **0.01204 (FAIL)** / 0.01687 | 0.02554 / 0.03316 | 0.02515 / 0.03298 | **0.02870 (FAIL)** / **0.03620 (FAIL)** | **0.00358 (FAIL)** / **0.00480 (FAIL)** | 90.47 |

Notice that even `ctrl6_a_strong_competent` (an upgraded C++ Eigen solver that beats sensitivity ceilings) fails **4 competing continuous axes across 3 distinct fidelity families** (`rna_response_pooled` by `-14.1%`, `atac_response_pooled` by `-10.5%`, `conditional_contrast_pooled` by `-54.3%`, `conditional_contrast_worst` by `-11.4%`, `assay_error_pooled` by `-34.2%`, `assay_error_worst` by `-5.3%`), plus `min_col_deg >= 4` on `N=12` probes. The archived Round 0 winner (`ctrl5_r0_winner`) fails all 12 fidelity checks by `1.7x–5.0x`.

---

## 4. Native Harbor 0.28.0 Baseline & Headroom Summary

- **Harbor `oracle` job**: `bme-238-naturecommun-multi-modal-diffusion-oracle` — `reward = 1.0`, `0` exceptions, `34/34` checks passed, verifier runtime **`50.037s`** (`12.0x` below `verifier.timeout_sec = 600.0`), peak RSS **`1630.3 MiB`** (`parent 543.5 + 2 * 543.4 < 2048.0 MiB`), `0` extra child processes.
- **Harbor `nop` job**: `bme-238-naturecommun-multi-modal-diffusion-nop` — `reward = 0.0`, `0` exceptions, `14/34` checks passed, verifier runtime `0.769s`.

| Measure | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Cohort | Worst Ceiling | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `rna_response` | 0.007796 | 0.0108 | **+27.82%** | 0.010543 (`C12`) | 0.0179 | **+41.10%** |
| `atac_response` | 0.007814 | 0.0109 | **+28.31%** | 0.010347 (`C12`) | 0.0182 | **+43.15%** |
| `rna_sensitivity` | 0.029787 | 0.0418 | **+28.74%** | 0.039192 (`C12`) | 0.0688 | **+43.03%** |
| `atac_sensitivity` | 0.029779 | 0.0416 | **+28.42%** | 0.038014 (`C12`) | 0.0686 | **+44.59%** |
| `conditional_contrast` | 0.012419 | 0.0186 | **+33.23%** | 0.016495 (`C12`) | 0.0325 | **+49.25%** |
| `assay_error` | 0.001953 | 0.00267 | **+26.85%** | 0.002630 (`C12`) | 0.00456 | **+42.32%** |

All requirements pass cleanly; status is **`ready_for_c`**.
