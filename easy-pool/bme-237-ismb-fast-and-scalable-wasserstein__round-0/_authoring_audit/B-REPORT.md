# Role B Blind Independent Verifier Report — `bme-237-ismb-fast-and-scalable-wasserstein`

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or freezing the hidden verifier (`tasks/bme-237-ismb-fast-and-scalable-wasserstein/tests/`), **only** the public agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected. `tasks/bme-237-ismb-fast-and-scalable-wasserstein/solution/` and Role A private files were never read.

- **SHA-256 & Day-1 Anonymity**: All 12 files listed in `PUBLIC-HANDOFF.md` matched their published SHA-256 digests byte-for-byte. Recursive text scans across `instruction.md`, `task.toml`, and `environment/` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared path, or mirror URL leaks.
- **Container & Base Image**: `environment/Dockerfile` builds cleanly from authorized `bmebench-base-compbio-gpu:arm64`, preserves the default root user required by Harbor, and caps CPU thread pools (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: The workspace directly integrates the real upstream 1-Lipschitz Neural Optimal Transport architecture (`panel/layers.py`: `GroupSort`, `CayleyLayer`, `cayley`; `panel/models.py`: `LBNN`; `panel/geometry.py`: `Geometry` computing exact Kantorovich potential `score = -phi(x)`, unit transport ray `direction = -grad phi(x)`, and `transport(steps)` for 48-marker single-cell perturbation reconstruction). The inverse problem requires recovering cell-specific 9-dose saturating Hill transport fields (4 unobserved intermediate doses) from pooled 3-well x 5-dose noisy dual-detector histograms across 160 independent gates per plate.
- **Contract Clarity**: `CONTRACT.md` specifies every input array, geometry law, exact multinomial forward probability `P(field)`, hard feasibility tolerance (`1e-8`, no clamping), all 5 gate-level error metrics, 12-regime x 3-plate aggregation, unrounded float64 ceilings, and resource limits (480 s subprocess timeout, 2 CPUs, 3 GiB working memory) with zero ambiguity or contradiction.

---

## 2. Independent Hidden Verifier Architecture

Location: `tasks/bme-237-ismb-fast-and-scalable-wasserstein/tests/` (`test.sh`, `grade.py`, `gen_plates.py`).

### Integrity, Isolation & Anti-Bypass Controls
1. **Byte-for-byte immutability check**: Verifies SHA-256 of `/workspace/panel/__init__.py`, `panel/geometry.py`, `panel/layers.py`, `panel/models.py`, and `run.py` against shipped digests.
2. **Clean read-only staging**: Copies only those 5 immutable files plus `/workspace/panel/ot.py` into a fresh temporary staging directory, marks the package read-only, runs from an empty working directory (ignoring any stray `/workspace` files), and confirms zero writes to either staged or `/workspace/panel/` files.
3. **Anti-bypass `Geometry` inheritance check**: In an isolated subprocess, verifies `issubclass(Transport, Geometry)` and that `Transport(mini)` preserves `self.phi`, `self.score`, `self.direction`, and `self.transport` identically to `Geometry(mini)` (`atol=1e-12`).
4. **Single isolated subprocess execution**: Runs staged `run.py` once across all 36 deterministically generated hidden plates (interleaved across regimes `rep=0..2`, `reg=0..11` to prevent cross-plate regime caching), enforcing the `480 s` wall-clock timeout and monitoring peak working memory (`VmHWM` / `RUSAGE_CHILDREN.ru_maxrss <= 3072 MiB`).
5. **Exact physics & hard-validity checks (`tol = 1e-8`, no clamping)**:
   - Exact ray-linear `LBNN` construction via stereographic Cayley inversion prescribing `q1[2k] <= q1[2k+1]` (exact convex `-phi` with ray error `< 1e-9` across `[0, 6]` and verified zero activation ties at controls `> 1e-5`), with cells pushed along exact rays for controlled untreated score spacing while preserving rich `GroupSort` direction heterogeneity.
   - Verifies output format (`np.ndarray`, `float64`, `(160, 9, 40)`, finite), distance range `[0, 6]`, dose monotonicity, nonnegative reconstructed markers `y = geom.transport(s) >= 0`, and phenotype rank preservation via exact `-geom.phi(y)` in ascending untreated score order.

### 12 Adversarial Hidden Regimes (3 Independent Plates x 160 Gates = 480 Gates/Regime; 5,760 Gates Total)

| Regime | Primary Physical Axis Stressed | Key Parameters |
|---|---|---|
| `R01_reference_balanced` | Baseline coupled assay | Moderate texture (`k^{-1.45}`), `MIX_MED`, `sigma 0.14–0.20`, yield `16k–23k`, `dir_het=0.70` |
| `R02_high_texture_rich` | High local response texture (`k=1..6`) | Large amplitudes (`[0.21, 0.29, 0.23]`), slow decay `k^{-1.20}`, stresses `Local`/`Cell`/`Detector` |
| `R03_flat_low_texture` | Overfitting stress (near-flat gates) | Tiny texture (`[0.015, 0.020, 0.015]`), tight gate `sd0`, lower yield `11.5k–16.5k` |
| `R04_heavy_exposure_overlap` | Ill-conditioned 3x5 dose mixing | `MIX_OVERLAP` (`[0.36..0.05]`), stresses `Dose`/`Mean` unmixing & unobserved doses |
| `R05_high_detector_noise` | Heavy dual-detector Gaussian blur | `sigma_0, sigma_1 in [0.30, 0.40]`, deconvolution stress |
| `R06_asym_noisy_det0_sharp_det1` | Asymmetric detector reliability (Det 0 degraded) | `sigma_0 in [0.42, 0.56]`, `sigma_1 in [0.11, 0.16]`, strong reporter alignment `0.55–0.85` |
| `R07_asym_sharp_det0_noisy_det1` | Asymmetric detector reliability (Det 1 degraded) | `sigma_0 in [0.11, 0.16]`, `sigma_1 in [0.42, 0.56]`, weak reporter alignment `0.10–0.45` |
| `R08_low_yield_sparse` | Finite-sample multinomial shot noise | Low event yields `11k–15.5k` per histogram, stresses `Detector`/`Mean` |
| `R09_high_dir_heterogeneity` | Strong 48D `LBNN` `GroupSort` ray diversity | `dir_het=1.60`, `orth_spread=0.85`, mixed-sign `reporter` alignment `[-0.45, 0.80]` |
| `R10_steep_shifted_ec50` | Shifted gate means & steep cooperativity | Shifted `log C` (`mu=0.25, sd=0.34`), steep `log h` (`mu=0.45`), stresses `Dose` |
| `R11_ch_texture_asym` | Asymmetric parameter texture (`C, h` vs `A`) | Flat `log A` (`0.04`) with strong `log C`/`log h` texture (`0.32/0.28`, `k^{-1.25}`) |
| `R12_boundary_tight_constraints` | Boundary proximity (`y >= 0`, `s <= 6`, rank order) | Higher `log A` (`mu=0.30`), `x_floor=1.1`, `min_y_floor=0.08`, tight `min_rank_gap=0.004` |

Total mandatory checks: **76** across **15 families** (`integrity_and_interface` 6, `hard_validity` 5, 12 regimes x 5 = 60, `pooled_slas` 5).

---

## 3. Blind Wrong-Control Discrimination Matrix

All 5 independent wrong controls (stored privately in `authoring/bme-237-ismb-fast-and-scalable-wasserstein/b-controls/`) were executed against the frozen `/tests/test.sh` inside Docker (`--cpus=2`):

| Control | Description | Reward | Passed / Total | Subprocess (s) | Pooled `Cell` (`<=0.01625`) | Pooled `Mean` (`<=0.00546`) | Pooled `Local` (`<=0.00392`) | Pooled `Dose` (`<=0.00968`) | Pooled `Detector` (`<=0.00448`) | Failed Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nop` | Untouched starter (zero field) | **0.0** | 13 / 76 | 2.41 | 0.62636 | 0.59917 | 0.00882 | 0.11743 | 0.32967 | All 12 regimes + `pooled_slas` (5/5) |
| `standalone_bypass` | Ignores `Geometry` / `LBNN` | **0.0** | 1 / 2 | — | — | — | — | — | — | `integrity_and_interface` (`ot_transport_interface`) |
| `static_k0_hill` | Both detectors, exact NLL, gate-constant Hill (`k=0` only) | **0.0** | 17 / 76 | 86.77 | 0.08379 | 0.04387 | 0.00882 | 0.03529 | 0.04199 | 11/12 regimes + `pooled_slas` (5/5) |
| `decoupled_det0_only` | Full 7-mode cosine Hill on Detector 0 only (ignores Det 1) | **0.0** | 34 / 76 | 94.02 | 0.04174 | 0.00761 | 0.01521 | 0.01321 | 0.01751 | 10/12 regimes + `pooled_slas` (5/5) |
| `strong_competent_baseline` | Bug-free multi-start converged 7-mode cosine Hill, both detectors, exact Gaussian bin likelihood & Fisher scoring, fixed `15*k^2` penalty (no plate-level adaptive EB) | **0.0** | 64 / 76 | 355.67 | **0.01674** (-3.0%) | **0.00660** (-21.0%) | **0.00480** (-22.5%) | 0.00654 (+32.5%) | **0.00489** (-9.1%) | `R02` (4/5), `R03` (1/5), `R05` (1/5), `R06` (1/5), `pooled_slas` (4/5), `hard_validity` (1/5) |

Every wrong control — including the full converged `strong_competent_baseline`, which fails 4 of 5 pooled SLAs and 4 distinct hidden regimes quantitatively — scored `0.0`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` and `nop`)

Executed via native `harbor run -e docker` with 0 exceptions:

- **Harbor `oracle`**: `reward.txt == 1.0`, **76 / 76** checks passed, `0` exceptions.
  - Plate generation: `4.777 s`, candidate subprocess: `31.203 s`, total verify time: **`40.183 s`** (`verifier.timeout_sec = 600.0 s` = **14.9x** oracle verify time, well above `>= 4x`).
  - Peak RSS memory: **`798.49 MiB`** (`<= 3072 MiB` budget).
- **Harbor `nop`**: `reward.txt == 0.0`, **13 / 76** checks passed (`63` failed), `0` exceptions.
  - Total verify time: `11.169 s`, peak RSS: `801.58 MiB`.

### Oracle Quantitative SLA & Headroom Table

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Max-Regime | Worst Regime | Regime Ceiling | Max-Regime Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| **Cell** | `0.011307` | `0.01625` | **+30.42%** | `0.014950` | `R06_asym_noisy_det0_sharp_det1` | `0.02000` | **+25.25%** |
| **Mean** | `0.004342` | `0.00546` | **+20.48%** | `0.005100` | `R04_heavy_exposure_overlap` | `0.00620` | **+17.73%** |
| **Local** | `0.003000` | `0.00392` | **+23.47%** | `0.003828` | `R06_asym_noisy_det0_sharp_det1` | `0.00478` | **+19.92%** |
| **Dose** | `0.005203` | `0.00968` | **+46.25%** | `0.006695` | `R10_steep_shifted_ec50` | `0.01327` | **+49.54%** |
| **Detector** | `0.003668` | `0.00448` | **+18.12%** | `0.004318` | `R08_low_yield_sparse` | `0.00512` | **+15.66%** |

### Oracle Per-Regime Breakdown (480 Gates per Regime)

| Regime | Cell | Mean | Local | Dose | Detector |
|---|---:|---:|---:|---:|---:|
| `R01_reference_balanced` | 0.01098 | 0.00423 | 0.00305 | 0.00508 | 0.00379 |
| `R02_high_texture_rich` | 0.00869 | 0.00358 | 0.00255 | 0.00446 | 0.00376 |
| `R03_flat_low_texture` | 0.01163 | 0.00465 | 0.00267 | 0.00458 | 0.00375 |
| `R04_heavy_exposure_overlap` | 0.01237 | 0.00510 | 0.00315 | 0.00597 | 0.00316 |
| `R05_high_detector_noise` | 0.01335 | 0.00414 | 0.00353 | 0.00515 | 0.00284 |
| `R06_asym_noisy_det0_sharp_det1` | 0.01495 | 0.00462 | 0.00383 | 0.00617 | 0.00341 |
| `R07_asym_sharp_det0_noisy_det1` | 0.01000 | 0.00444 | 0.00262 | 0.00474 | 0.00382 |
| `R08_low_yield_sparse` | 0.00859 | 0.00380 | 0.00214 | 0.00366 | 0.00432 |
| `R09_high_dir_heterogeneity` | 0.01175 | 0.00484 | 0.00312 | 0.00586 | 0.00370 |
| `R10_steep_shifted_ec50` | 0.01183 | 0.00451 | 0.00324 | 0.00670 | 0.00373 |
| `R11_ch_texture_asym` | 0.01075 | 0.00444 | 0.00313 | 0.00499 | 0.00401 |
| `R12_boundary_tight_constraints` | 0.00898 | 0.00342 | 0.00256 | 0.00426 | 0.00351 |

All 10 continuous SLAs exhibit `>= 15.66%` oracle headroom, with all binding metrics (`Mean`, `Local`, `Detector`) falling squarely in the `15.7%–23.5%` target headroom band. Status: **`ready_for_c`**.
