# Role A • Intermittent focal pacing in a cardiac sheet

## Round 1 change

The previous solver could treat preparations independently. It searched a bank of spot shapes, repaired merged contacts and fitted camera planes during nonlinear three-frame reconstruction. Its camera always sampled at the registered cell centers with unit gain. The new experiment keeps the same two submissions, keyword arguments, frame count and dose output. A solver can run unchanged. Its predictions now have to separate optical changes from an intermittent physical fault.

Each regime supplies 48 independent arrays. The four shots on each array share contact profiles and strengths up to small fluctuations and a single partial failure. The camera can translate by a fraction of a cell and change both mean sensitivity and its spatial gradient independently on every shot. Additive drift changes again at each exposure. Each shot starts from a different known textured state of activation and recovery. The eight regimes vary anisotropic conduction, step size, refractory state, number and shape of contacts, blur, read noise, transient corruption and occlusion. The hidden suite includes 1,536 shots, 4,608 measured exposures and 10,752 predicted time steps counted over shots.

Averaging all four dose maps erases the physical loss. Fitting four unrelated maps confuses optical changes with electrical changes. The two contrast losses score those errors separately, including genuine fluctuations on intact contacts. Core and Spill constrain the high-dose region and low-dose surround. Charge and Late constrain spatially integrated errors and propagation into the unobserved interval. All six pooled and 48 regime inequalities are mandatory.

## Numerical system and limits of interpretation

The source record in `PROVENANCE.md` identifies the pinned repository and paper. The tree visitor from `include/poly_utils.h`, transfer from `include/utils.h` and 2D recovery and ionic current from `examples/monodomain_DG2D.cc` remain on the executed path. The serial Q1 implementation uses consistent mass, directional interior penalties and insulated exterior faces. The 16 by 16 sheet has 1,024 independent fine nodal values and 64 coarse values. The submitted blocks must reproduce all four bilinear modes against fixed native tree labels. Every estimated impulse enters a seven-step two-level PCG replay with a Cholesky solve on the inherited operator, forward and reversed polynomial smoothing, and per-shot integrated mass balance. Direct sparse solves produce the hidden clean trajectory. These optical and fault experiments are synthetic benchmark extensions. They do not establish patient safety or reproduce distributed scaling.

The reference uses a constrained sparse initial estimate, shared elliptical profiles with third-order corrections, robust simultaneous fits of optical and contact parameters, and adaptive coupling of intact amplitudes. The nonlinear states use the supplied physical operators. Derivatives use an approximate projected reaction correction. The reference contains no suite settings, seed lookups, labels or external data. It can miss a weak or occluded spot. Acceptance is statistical across each regime.

## Checks and reproducibility

* `r1/smoke.log` records the blank interface probe plus independent checks of face and volume integration, mass, symmetry, no-flux mode, positive definiteness, tree sizes, camera normalization and the native update. `r1/smoke_contrasts.log` checks the translated kernel and optical derivatives, a fault localized to one shot, a common bias, zero error and all six vectorized losses against scalar calculations.
* `review.py` checks UTF-8, provenance strings, links, syntax and exact agreement of the twelve contract and verifier limits. `PUBLIC-HANDOFF.md` hashes only public content. `r1/freeze.sha256` covers the complete task. `r1/parse.log` records Harbor task parsing. All Docker tests used offline networking, two CPUs, the four requested two-thread environment variables, a 3 GiB cgroup and automatic container removal. The reference and verifier cap internal BLAS at one thread. The Harbor environment also specifies offline networking and 3072 MiB.
* Build from the task environment with tag `bmebench-a-bme-253-cmame-an-agglomeration-based-multi:r1`. From this authoring directory run `./run.sh smoke dev1 dev2 freshA freshB r0_winner strong_competent_baseline shared_geometry decoupled_or_static standalone_bypass nop`. Run `python3 r1/verify.py` to recompute the decision and verify identical output hashes within seed. The Role A verifier is a private calibration harness. Role B still needs an independent blind implementation and validation.

## Development and independent validation

Calibration used independent development draws. The first holdout (1017965530) passed with 25.32% pooled Loss headroom. It became a calibration sample when the pooled Loss cap changed from 0.00338 to 0.00330. Only the acceptance comparison changed. The task content hashes at both stages are in `r1/cal/freeze.sha256` and `r1/pre-network.sha256`. The later metadata update made offline networking explicit. The solution, generator, physical solver, metrics and all other caps were frozen before drawing 3380121036. Both seeds below were run twice. The two outputs for each seed match byte for byte, including every shot in each regime. Fresh validation covers new arrays and optical realizations within the same eight regime families. It does not guarantee the same margins on arbitrary new regime definitions.

| Trial | Seed | Reward | Verify s | Budget / time | Peak MiB | Max PCG steps |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 4186932 | 1.0 | 111.58 | 5.38× | 845.0 | 5 |
| dev2 | 4186932 | 1.0 | 123.98 | 4.84× | 834.8 | 5 |
| freshA | 3380121036 | 1.0 | 121.92 | 4.92× | 856.3 | 5 |
| freshB | 3380121036 | 1.0 | 122.77 | 4.89× | 839.4 | 5 |

Headroom is 100 × (1 − measured / limit). Worst is the maximum regime mean on that axis. The verifier uses full precision. The tables show rounded values.

| Lock | Metric | Cap | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Core | 0.0194 | 0.01530329 | 21.12% | 0.01556556 | 19.77% |
| pooled | Spill | 0.00215 | 0.00170168 | 20.85% | 0.00174971 | 18.62% |
| pooled | Loss | 0.0033 | 0.00270384 | 18.07% | 0.00269158 | 18.44% |
| pooled | Intact | 0.00174 | 0.00138957 | 20.14% | 0.00136035 | 21.82% |
| pooled | Late | 0.00342 | 0.00265041 | 22.50% | 0.00269530 | 21.19% |
| pooled | Charge | 0.0349 | 0.02769876 | 20.63% | 0.02825674 | 19.04% |
| worst | Core | 0.0214 | 0.01672170 | 21.86% | 0.01805871 | 15.61% |
| worst | Spill | 0.00254 | 0.00195394 | 23.07% | 0.00206108 | 18.85% |
| worst | Loss | 0.00386 | 0.00295145 | 23.54% | 0.00302273 | 21.69% |
| worst | Intact | 0.00199 | 0.00158549 | 20.33% | 0.00158983 | 20.11% |
| worst | Late | 0.0045 | 0.00345314 | 23.26% | 0.00355196 | 21.07% |
| worst | Charge | 0.04 | 0.03134261 | 21.64% | 0.03105490 | 22.36% |

## Private discrimination checks

The original run left no workspace snapshot. `a-controls/r0_winner/restore.py` replays the source edits from the session log. `r1/check_archive.sh` installs the same two restored files for the archived grader. The old and new evaluations have matching SHA-256 hashes for both files. The winner completed every physical replay on the new inputs. It failed all six pooled limits and all eight regimes.

| Control | Reward | Failed regimes | Core | Spill | Loss | Intact | Late | Charge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r0_winner` | 0.0 | 8 | 0.101872 | 0.011021 | 0.042374 | 0.031962 | 0.021751 | 0.237048 |
| `strong_competent_baseline` | 0.0 | 8 | 0.030342 | 0.003150 | 0.013098 | 0.008893 | 0.006015 | 0.060459 |
| `shared_geometry` | 0.0 | 8 | 0.017896 | 0.001729 | 0.004122 | 0.002947 | 0.003927 | 0.036369 |
| `decoupled_or_static` | 0.0 | 8 | 0.127947 | 0.062728 | 0.067140 | 0.046993 | 0.102690 | 1.083003 |
| `standalone_bypass` | 0.0 | Transfer | — | — | — | — | — | — |
| `nop` | 0.0 | Transfer | — | — | — | — | — | — |

Values are pooled losses. The upgraded independent-shot baseline estimates camera displacement, spatial gain, three affine planes and asymmetric contact profiles using robust coupled nonlinear replay within each shot. The shared-geometry control fits all four shots together and allows four private amplitudes per site. It passes pooled Core and Spill while failing Intact in every regime. The static control uses normalized masked smoothing and a first-exposure voltage difference with valid transfer. The standalone control installs the complete working estimator with the starter transfer. The untouched starter also fails bilinear reproduction.

All controls ran inside Docker. The prior winner and both upgraded controls ran with the earlier, looser pooled Loss cap and scored zero. The first development reference run also used this earlier cap and passed both versions. No hidden data or predictions changed. `r1/verify.py` reconstructs the earlier verifier file hash from the final source with just that scalar restored. `r1/confirm.sh` independently rechecks the unrounded regime arrays in the final image with the final verifier constants. See `r1/confirm.log`, `r1/evidence.json` and each named log. The two transfer failures have no numerical scores.

No blind frontier-agent attempt on the new task was made. The evidence establishes rejection of these actual implementations.
The archived grader accepted the reconstructed winner on 39/39 checks with reward 1.0. Across the twelve archived regime metric records and five pooled records, the largest absolute numerical discrepancy from the original trial was 0. See `r1/compare_archive.py` for the comparison. The new task returned 0.0 on those same source files.
