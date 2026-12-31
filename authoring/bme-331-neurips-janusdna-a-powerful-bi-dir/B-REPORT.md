# Role B Independent Verifier & Discrimination Report — `bme-331-neurips-janusdna-a-powerful-bi-dir`

## 1. Blind Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 checksums of all 7 agent-facing files against `PUBLIC-HANDOFF.md` (100% match). Recursive scan across `instruction.md`, `task.toml`, `environment/**`, and our hidden verifier `tests/**` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks.
- **Container & Base Image**: `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` with default root user (Harbor Codex compatible) and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: `environment/model.py` directly embeds the real upstream bidirectional masked attention + repositioning fusion mechanism (`repeat_kv`, `Fusion.forward` with `mask1..mask4` exponential-decay attention `exp(-2.6*(|i-t|-1))`, and `final_fusion_repos_formasked`), coupled to a genuinely coupled synthetic 4-channel sequencing-by-synthesis quality-control inference problem (8 homologous DNA templates, phase slippage, persistent dye contamination tracts, optical channel mixing/permutation/gain/negative offsets, isolated erroneous dye incorporations, burst dropouts, imperfect boundary flags, and exact leave-one-cycle-out causality).
- **Contract Clarity**: `CONTRACT.md` is self-consistent and unambiguous across shapes, dtypes, channel indexing (`15*s + 5*h + d`), exact causality/read-independence tolerance (`atol=1e-5, rtol=0`), exact float64 log-softmax scoring, and all 10 binary evaluation limits across 12 hidden runs.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-331-neurips-janusdna-a-powerful-bi-dir/tests/`)
- **Files**: `test.sh` (`chmod +x`), `verifier_main.py`, `hidden_suite.py`, `ref_fusion.py`. No `tests/Dockerfile` (Harbor 0.28.0 main-container verifier architecture).
- **Isolation & Anti-Bypass**:
  - Copies ONLY `/workspace/model.py` into a fresh `mkdtemp` directory (`trap cleanup EXIT`) and imports it with stdout/stderr captured (enforcing zero import-time output).
  - Verifies exact byte-for-byte prefix integrity before `raise NotImplementedError` (length `4724`, SHA-256 `454d43df58137075dea68ae003ba360fe4fd577e20c836119d7fd92fb7f1c951`).
  - Explicitly verifies `candidate.Fusion.forward` was not monkey-patched after the prefix AND always scores candidate `(left, right)` streams through the verifier's own immutable `ReferenceFusion.forward`.
  - Instantiates a fresh `Fusion()` for every call, checks input immutability bit-for-bit (including `NaN` masks), and verifies determinism/statelessness across interleaved regimes.
- **10 Hidden Verification Families (`35` total mandatory checks)**:
  - `F0_contract_prefix_and_import` (5 checks): file presence, exact fixed prefix hash, clean isolated import, zero import output, `Fusion.encode` present & `Fusion.forward` not monkey-patched.
  - `F1_interface_bounds_immutability_edge_cases` (4 checks): minimum contract dimensions (`B=1, T=7, C=64`) format/dtype/range `[-100, 100]`, input immutability, determinism & cross-call statelessness, edge cases (100% `NaN` query read, extreme negative/positive detector intensities, dropped endpoints, all-True interior flags).
  - `F2_causality_anticausality_read_independence` (3 checks): strict left-stream causality under finite shifts and `NaN` flips across cuts `(1, 5, 10, 17)` (`atol=1e-5, rtol=0`), strict right-stream anti-causality across cuts `(0, 6, 12, 16)` (`atol=1e-5, rtol=0`), and query read independence via single-read re-batching & adversarial extreme/`NaN` companion reads checking ALL components including unused endpoints `left[:, T-1, :]` and `right[:, 0, :]`.
  - `F3_regime_homology_and_preferred_successors` (2 runs: `R1a_homology_pairs_succ`, `R1b_superfamily_cyclic`): high-homology paired/superfamily templates with strong asymmetric preferred-successor transitions.
  - `F4_regime_optical_crosstalk_and_correlated_noise` (2 runs: `R2a_optical_crosstalk_neg_bg`, `R2b_anisotropic_gain_perm`): heavy 4×4 spectral bleed-through (`0.52–0.55`), channel permutation, wide anisotropic gains (`1.4–4.6`), negative dark-current baselines (`-8.5` to `-2.0`).
  - `F5_regime_outliers_and_contamination_tracts` (2 runs: `R3a_heavy_outliers_clean_vs_dye`, `R3b_dense_contamination_outliers`): elevated isolated erroneous dye incorporation (`12%–13%`) alongside persistent dye contamination tracts (`d=1..4`).
  - `F6_regime_phase_slippage_and_homopolymers` (2 runs: `R4a_phase_slip_homopolymer`, `R4b_rapid_phase_high_repeat`): frequent phase slips including direct `±2` jumps on homopolymer-rich panels (`p=0.28–0.30`).
  - `F7_regime_burst_dropouts_and_horizon_extremes` (2 runs: `R5a_short_horizon_burst_drop`, `R5b_long_horizon_heavy_bursts`): Gilbert-Elliott multi-cycle `NaN` bursts across short (`T=14`, heavy endpoint weight) and long (`T=96`) horizons.
  - `F8_regime_coupled_jumps_noisy_flags_small_cal` (2 runs: `R6a_coupled_jumps_noisy_flags`, `R6b_small_cal_weak_flags_coupled`): simultaneous multi-factor `(s, h, d)` boundary jumps, high false-alarm flags (`12%`) or weak recall flags (`56%–60%`), and small calibration batches (`C=128`).
  - `F9_aggregate_12run_slas_and_resources` (11 checks): all 5 unweighted 12-run mean limits, all 5 worst-run limits from `CONTRACT.md`, and peak RSS `<= 3072 MiB`.

## 3. Discrimination Controls Matrix (Independent Blind Suite)
All control scripts are kept privately in `authoring/bme-331-neurips-janusdna-a-powerful-bi-dir/b-controls/` (never inside `tasks/`). Every manual container run used `--rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2`, and the temporary verify image was removed afterwards.

| Control | Description | Expected | Reward | Checks Passed | Failed Families | Key Failing Metrics / Violations |
|---|---|---:|---:|---:|---:|---|
| `ctrl0_blind_ref_full` | Independent blind Bayesian 120-state HMM + EM outlier mix + full 4×4 cov + exact attention deconvolution | `1.0` | `1.0` | `35/35` | `0` | All pass (`mean s=0.2604, h=0.1251, d0=0.0421, d+=0.0451, nuc=0.1649`) |
| `ctrl1_nop` | Untouched starter `model.py` (`NotImplementedError`) | `0.0` | `0.0` | `5/8` | `3` | Fails `F1`, `F2`, `F3` immediately on `NotImplementedError` |
| `ctrl2_standalone_bypass` | Monkey-patches `Fusion.forward` + leaks global read mean | `0.0` | `0.0` | `10/35` | `9` | Fails `fixed_forward_not_monkeypatched`, `F2` causality/anti-causality, and all accuracy regimes `F3..F9` |
| `ctrl3_decoupled_naive` | Valid prefix & strictly causal; static per-cycle diagonal Gaussian classifier ignoring transitions, flags, outliers, deconvolution | `0.0` | `0.0` | `13/35` | `7` | Fails all 12 runs and all 10 SLAs (`mean s=1.847, h=0.959, d0=0.371, d+=0.389, nuc=1.079`) |
| `ctrl4_strong_gaussian_hmm` | **Strong competent baseline #1**: Full 120-state HMM + exact deconvolution + flags + preferred successors + coupled jumps + full 4×4 cov, standard Gaussian emission (no outlier-incorporation mixture) | `0.0` | `0.0` | `25/35` | `4` | Fails 6/10 SLAs & 4 runs (`mean s=0.4417>0.327`, `max s=0.7782>0.648`, `mean h=0.2165>0.156`, `max h=0.2929>0.251`, `mean nuc=0.2808>0.234`, `max nuc=0.3431>0.328`) |
| `ctrl5_strong_uniform_succ_hmm` | **Strong competent baseline #2**: Full 120-state HMM + exact deconvolution + EM outlier mix + flags + full 4×4 cov, uniform off-diagonal template transitions (ignores preferred successors & coupled jumps) | `0.0` | `0.0` | `32/35` | `2` | Fails `R1b_superfamily_cyclic`, `mean_s_sla` (`0.3415>0.327`), `max_s_sla` (`0.7118>0.648`) |
| `ctrl6_strong_no_flags_hmm` | **Strong competent baseline #3**: Full 120-state HMM + exact deconvolution + EM outlier mix + preferred successors + coupled jumps + full 4×4 cov, ignoring `flags` | `0.0` | `0.0` | `20/35` | `5` | Fails 9/10 SLAs & 6 runs (`mean s=0.3513, h=0.2061, d0=0.0842, d+=0.0863, nuc=0.2479`; `max s=0.6730, h=0.2877, d0=0.1162, d+=0.1546`) |
| `ctrl7_strong_norm_leak` | Full blind Bayes-optimal HMM with subtle `1e-3` per-read global mean subtraction | `0.0` | `0.0` | `33/35` | `1` | Passes all 12 accuracy runs, caught cleanly on `left_stream_strict_causality` & `right_stream_strict_anticausality` |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Fair Headroom Table
- **Harbor `oracle` job**: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-331-neurips-janusdna-a-powerful-bi-dir-oracle`
  - Reward: **`1.0`**, Trials: `1`, Exceptions: **`0`**, Checks: **`35/35`**, Total Harbor runtime: `17s`, Verifier execution time: **`1.091s`** (`550×` below `verifier.timeout_sec = 600.0`), Peak RSS: **`593.88 MiB`** (`5.2×` below `3072 MiB` budget).
- **Harbor `nop` job**: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-331-neurips-janusdna-a-powerful-bi-dir-nop`
  - Reward: **`0.0`**, Trials: `1`, Exceptions: **`0`**, Checks: **`5/8`**, Verifier execution time: **`0.076s`**.

| Metric | Oracle Value | Blind Ref Value | `ctrl4` Strong Gaussian HMM | `CONTRACT.md` Limit | Oracle Fair Headroom |
|---|---:|---:|---:|---:|---:|
| `mean s` | `0.25831` | `0.2604` | `0.4417` (FAIL) | `<= 0.3270` | **+21.0%** |
| `max s` | `0.52351` | `0.5319` | `0.7782` (FAIL) | `<= 0.6480` | **+19.2%** |
| `mean h` | `0.12637` | `0.1251` | `0.2165` (FAIL) | `<= 0.1560` | **+19.0%** |
| `max h` | `0.20242` | `0.1810` | `0.2929` (FAIL) | `<= 0.2510` | **+19.4%** |
| `mean d0` | `0.04384` | `0.0421` | `0.0466` | `<= 0.0570` | **+23.1%** |
| `max d0` | `0.07039` | `0.0618` | `0.0722` | `<= 0.0980` | **+28.2%** |
| `mean d_pos` | `0.04743` | `0.0451` | `0.0543` | `<= 0.0655` | **+27.6%** |
| `max d_pos` | `0.09720` | `0.0914` | `0.1017` | `<= 0.1160` | **+16.2%** |
| `mean nuc` | `0.16621` | `0.1649` | `0.2808` (FAIL) | `<= 0.2340` | **+29.0%** |
| `max nuc` | `0.25256` | `0.2250` | `0.3431` (FAIL) | `<= 0.3280` | **+23.0%** |

All 10 continuous SLAs achieve `>= 16.2%` fair oracle headroom (`+16.2%` to `+29.0%`, with binding continuous axes in `+16.2%` to `+23.1%`), 7/7 independent wrong controls fail `0.0`, and both Harbor `oracle=1.0` and `nop=0.0` pass with zero exceptions. Task is **READY FOR ROLE C**.
