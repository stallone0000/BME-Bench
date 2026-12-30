# Role B Blind Independent Grader Report — `bme-238-naturecommun-multi-modal-diffusion`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 hashes of all 8 public files against `PUBLIC-HANDOFF.md` and audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper title, author, venue, DOI, arXiv, GitHub URL, username, hostname, internal path, or mirror leaks found. Upstream `tests/LICENSE` preserved untouched outside the agent workspace.
- **Container & Harbor Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and retains default `root` user. `task.toml` allocates `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream multimodal single-cell diffusion components (`GaussianDiffusion`, `CrossAttentionBlock_cell`, `Decoder`) in `environment/backbone.py`. The problem requires jointly compressing paired RNA/ATAC cross-attention trajectories onto a single shared sparse bipartite support (`N*degree = 192` edges, `min_deg >= 4`) preserving both paired residual responses, exact own-input diagonal Jacobians (`DR`, `DA`), and held-out multimodal Poisson/Bernoulli decoder assay profiles.
- **Contract Clarity**: `CONTRACT.md` specifies all shapes, dtypes, tolerances, normalization rules, sign conventions, diagnostic head distributions, and exact scoring ceilings unambiguously.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Built independently from `CONTRACT.md` prior to inspecting `solution/`:
- `tests/cohorts.py`: Generates 12 deterministic hidden single-cell multiome cohorts (`48 cells/cohort = 576 cells total`) from overdispersed Negative Binomial RNA counts and binary Bernoulli ATAC peaks with shared latent programs, tied diagnostic heads (`144` genes, `288` peaks), and `GaussianDiffusion` trajectories spanning all 6 biological/physical axes (counts/dropout, chromatin accessibility, cell mixtures, signal strength, noise schedules `0..999`, and projection couplings `|cR|, |cA| in [0.15, 0.45]`, `sR, sA in {-0.8, +0.8}`). Includes frozen reference operators and independent central finite-difference Jacobian verification.
- `tests/grade.py`: Evaluates 24 mandatory checks across **7 distinct hidden test families** using two concurrent spawned worker processes (`ProcessPoolExecutor(max_workers=2)` with `torch.set_num_threads(1)` per worker) under `torch.no_grad()`:
  1. `integrity_and_antibypass` (5 cases): `backbone.py` SHA-256 byte-identity, clean module imports, `Profile(GaussianDiffusion)` / `Cell(CrossAttentionBlock_cell)` inheritance, unmodified `Profile.path`, and live weight / sign-flip anti-bypass probe on `Cell.sparse`.
  2. `interface_edge_and_determinism` (5 cases): non-grading shapes (`2x8 d=3`, `3x12 d=5`), independent central finite-difference Jacobian check (`<= 1e-7`), adversarial boundary states (tiny variance `1e-4`, bimodal ties, `999->0` clock, `(-0.45, +0.45)`), and strict bit-identical determinism & input/parameter immutability.
  3. `structural_certificate_invariants` (1 case over 576 cells): dtype/device/shape/finiteness, identical positive support `(W[0]>0)==(W[1]>0)`, exact `192` edges, `min_deg >= 4` on both sides, `min_w >= 1e-7`, row/col sums within `1e-9` of `1.0`, zero mutation.
  4. `sparse_operator_and_jacobian_fidelity` (2 cases over 576 cells): exact reconstruction of `(R, A, DR, DA)` within `1e-8` on all 576 cells and frozen `Decoder.decode` validity (finite nonnegative RNA means summing within `1e-7` of `s`; peak probabilities in `[0, 1]`).
  5. `response_fidelity_slas` (4 cases): pooled & worst-cohort ceilings for RNA response and ATAC response.
  6. `sensitivity_jacobian_slas` (4 cases): pooled & worst-cohort ceilings for RNA sensitivity and ATAC sensitivity.
  7. `assay_decoder_and_resource_slas` (3 cases): pooled & worst-cohort ceilings for held-out Hellinger+Brier assay error plus `< 3 GiB` total peak RSS budget.
- `tests/test.sh`: Crash-safe Harbor 0.28.0 verifier entrypoint with `trap cleanup EXIT`, deterministic thread caps, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission.

## 3. Wrong-Control Discrimination Matrix (6 Controls — All Failed `0.0`)
Private control implementations are stored in `authoring/bme-238-naturecommun-multi-modal-diffusion/b-controls/` (never inside `tasks/`).

| Control | Description | Reward | Cases Passed | Failed Families | Pooled RNA Resp (`<=0.00408`) | Pooled ATAC Resp (`<=0.00412`) | Pooled RNA Sens (`<=0.00865`) | Pooled ATAC Sens (`<=0.00860`) | Pooled Assay (`<=0.000860`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `6/24` | 6 | N/A | N/A | N/A | N/A | N/A |
| `ctrl2_standalone_bypass` | Non-inheriting standalone bypass | `0.0` | `2/3` | 1 (halted) | N/A | N/A | N/A | N/A | N/A |
| `ctrl3_decoupled_topk` | Exact `Cell.sparse` + attention top-k uniform weights | `0.0` | `13/24` | 4 | `0.61028` | `0.63073` | `0.64707` | `0.64432` | `0.130588` |
| `ctrl4_strong_competent` | Exact `Cell.sparse` + 2D-SVD stratified 8-regular support + exact nonlinear IRLS/L-BFGS-B simplex weights | `0.0` | `14/24` | 3 | `0.04156` | `0.04135` | `0.15111` | `0.14669` | `0.009223` |
| `ctrl5_strong_mean_only` | Exact `Cell.sparse` + core-periphery hub skeleton + exact nonlinear mean-only weights (ignores variance) | `0.0` | `12/24` | 4 | `0.14019` | `0.13567` | `1.42940` | `1.44226` | `0.032252` |
| `ctrl6_strong_uncoupled_carath` | Exact `Cell.sparse` + exact cleared-partition NNLS per direction merged without joint pruning + NNLS refit | `0.0` | `14/24` | 3 | `0.14754` | `0.14752` | `0.27931` | `0.27823` | `0.031876` |

Even the strongest competent controls (`ctrl4_strong_competent` and `ctrl6_strong_uncoupled_carath`), which pass all 14 integrity, edge-case, finite-difference Jacobian, structural, exact-sparse, and memory checks, fail all 10 quantitative SLAs across 3 families by `10x–36x`.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `24/24` cases passed, verifier runtime `41.6 s` (`57 s` total Harbor wall time; `timeout_sec = 600.0 s` gives `14.4x` safety margin `>= 4x`), estimated combined peak RSS `1623.2 MiB < 3072 MiB`, max sparse/Jacobian discrepancy `1.776e-15 <= 1e-8`, finite-difference Jacobian discrepancy `2.178e-10`.
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `6/24` cases passed, verifier runtime `2.75 s` (`19 s` total Harbor wall time).

### Oracle Quantitative Headroom Table (12 Cohorts x 48 Cells = 576 Cells)

| Measure | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Cohort Oracle | Worst Cohort ID | Worst Ceiling | Worst Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| RNA response | `0.003066` | `0.004080` | **24.86%** | `0.004316` | `c06_antagonistic_coupling` | `0.005450` | **20.81%** |
| ATAC response | `0.003085` | `0.004120` | **25.11%** | `0.004514` | `c06_antagonistic_coupling` | `0.005750` | **21.49%** |
| RNA sensitivity | `0.006531` | `0.008650` | **24.50%** | `0.009118` | `c06_antagonistic_coupling` | `0.012300` | **25.87%** |
| ATAC sensitivity | `0.006491` | `0.008600` | **24.53%** | `0.009620` | `c06_antagonistic_coupling` | `0.011950` | **19.50%** |
| Assay error | `0.000649` | `0.000860` | **24.48%** | `0.000922` | `c06_antagonistic_coupling` | `0.001130` | **18.38%** |

### Per-Cohort Oracle Breakdown

| Cohort | `(cR, cA)` | `(sR, sA)` | RNA Resp | ATAC Resp | RNA Sens | ATAC Sens | Assay Err |
|---|---|---|---:|---:|---:|---:|---:|
| `c00_balanced_multiome` | `(+0.26, +0.28)` | `(+0.8, +0.8)` | `0.00303` | `0.00295` | `0.00660` | `0.00675` | `0.000630` |
| `c01_shallow_dropout_rna` | `(+0.34, -0.24)` | `(+0.8, -0.8)` | `0.00358` | `0.00300` | `0.00753` | `0.00705` | `0.000732` |
| `c02_deep_open_chromatin` | `(-0.29, +0.35)` | `(-0.8, +0.8)` | `0.00335` | `0.00376` | `0.00752` | `0.00745` | `0.000728` |
| `c03_rare_subpopulation` | `(+0.40, +0.37)` | `(+0.8, +0.8)` | `0.00406` | `0.00385` | `0.00799` | `0.00755` | `0.000851` |
| `c04_asymmetric_rna_dominant` | `(+0.45, +0.18)` | `(-0.8, -0.8)` | `0.00408` | `0.00212` | `0.00734` | `0.00627` | `0.000811` |
| `c05_asymmetric_atac_dominant` | `(-0.18, -0.45)` | `(+0.8, -0.8)` | `0.00230` | `0.00413` | `0.00680` | `0.00774` | `0.000557` |
| `c06_antagonistic_coupling` | `(+0.39, -0.38)` | `(-0.8, +0.8)` | `0.00432` | `0.00451` | `0.00912` | `0.00962` | `0.000922` |
| `c07_weak_signal_early_noise` | `(+0.26, +0.33)` | `(+0.8, +0.8)` | `0.00183` | `0.00197` | `0.00327` | `0.00326` | `0.000394` |
| `c08_strong_signal_late_denoise` | `(-0.39, -0.36)` | `(-0.8, -0.8)` | `0.00088` | `0.00090` | `0.00151` | `0.00153` | `0.000189` |
| `c09_full_horizon_clock` | `(+0.38, +0.41)` | `(+0.8, -0.8)` | `0.00423` | `0.00420` | `0.00872` | `0.00862` | `0.000870` |
| `c10_discordant_assays` | `(-0.34, +0.36)` | `(-0.8, +0.8)` | `0.00396` | `0.00439` | `0.00900` | `0.00888` | `0.000861` |
| `c11_weak_coupling_heavy_tail` | `(+0.15, -0.15)` | `(+0.8, +0.8)` | `0.00116` | `0.00123` | `0.00297` | `0.00316` | `0.000248` |

## 5. Verdict
`ready_for_c` — Independent verifier complete, 6 wrong controls rejected (`0.0`), Harbor 0.28.0 double baseline verified (`oracle=1.0`, `nop=0.0`, `0` exceptions), `18.38%–25.87%` fair oracle headroom across all 10 continuous SLAs, and temporary Docker verification image removed cleanly.
