# Role A repair of bidirectional registration

## Failure and correction

The original solution reproduced 16/18 on the independent suite. Spatial gain variation led to excessive second differences in the estimated displacement, including outside the tissue mask. Pairs 8 and 9 measured 0.007257449 and 0.006845177 inverse mm. A spline weight of 400 passed but left under 5% bending margin. The final head uses a uniform free-endpoint curvature penalty of 800 on all three axes for every scan. It forms the small filter matrices in CPU float64 and applies them to CUDA float32 fields. Six corrections solve for a stationary update that realizes the smoothed, inverse-consistent map through the installed decoder. This trades some tissue accuracy for smoother fields. Mean RMS rose from 0.0710 to 0.0875 mm.

The solution passed the original frozen tests before calibration (repair/frozen-pass). The 0.00470 per-pair bending limit stays fixed. Nine other limits were tightened together in the contract and evaluator to keep the five mean and five worst-case margins in range. The frozen evaluator and contract are archived there for comparison. No changes to scans, masks, metrics, seeds, deployment, resource caps or topology rules. The previous B report and frozen hashes describe the pre-repair version.

## Execution

PROVENANCE.md maps the pinned upstream implementation and paper to the GPU kernel, multi-head neighborhood expectation, pyramid and velocity integrator. Two patch projections drive the initial antisymmetric global search and local updates. Robust gain-compensated gradient solves, inverse correction and regularization refine these votes. The installed decoder composes both pull maps with five squarings at each update. This cropped phantom experiment uses deterministic pairwise inference without trained weights or claims of clinical validation.

The isolated worker verifies at least 13 native calls per pair, CUDA float32 tensor contracts, input versions and sensitivity above 1e-5 voxel RMS to removing the modes at each level. Four hashes protect the decoder, operators, kernel source and shared object against ordinary changes. Root access precludes hostile-code isolation. All checks passed across 16 pairs and ten regimes covering oblique motion, breathing, nonlinear response, streaks, spatial bias, lesions, thin slabs, noise, shear and small motion.

## Calibration

Headroom is 100 × (limit − score) / limit. The two fresh offline Docker runs and native Harbor 0.28.0 agree exactly on all 16 score vectors, minima and means. All three returned 18/18 and reward 1.0.

| Axis | Reduction | Score | Limit | Headroom |
|---|---|---:|---:|---:|
| rms | Mean | 0.08751232173 | 0.108 | 18.97% |
| rms | Worst | 0.1353172767 | 0.167 | 18.97% |
| tail | Mean | 0.127991261 | 0.158 | 18.99% |
| tail | Worst | 0.2032857303 | 0.251 | 19.01% |
| volume | Mean | 0.006715896812 | 0.0083 | 19.09% |
| volume | Worst | 0.01243849885 | 0.0154 | 19.23% |
| cycle | Mean | 0.0003277201811 | 0.000405 | 19.08% |
| cycle | Worst | 0.0003873624738 | 0.00048 | 19.30% |
| bend | Mean | 0.001810060465 | 0.00224 | 19.19% |
| bend | Worst | 0.003848434919 | 0.0047 | 18.12% |
| CUDA reserved bytes | Peak or elapsed | 1010827264 | 2147483648 | 52.93% |
| RSS plus CUDA bytes | Peak or elapsed | 2569437184 | 3221225472 | 20.23% |
| Harbor verification seconds | Peak or elapsed | 9.820287 | 600 | 98.36% |

Minimum determinant across both full grids was 0.71384172 against a strict positive requirement. Pairs 8 and 9 now measure 0.0036659218 and 0.0038484349 inverse mm. The verifier timeout is 61.1 times Harbor verification time.

## Docker gate

Run gate_bias.sh for the offline build and fresh two-CPU, 3 GiB GPU containers. Logs under repair/bias include the native Harbor job and clean1 and clean2 repetitions. An execution rejection counts as one failed check. Completed runs have one resource check, 16 pairs and one combined mean check. Multi-axis counts distinct regimes with at least two continuous failures on a single pair.

| Run | Passed | Failed | Reward | Multi-axis regimes | Mean failures or rejection |
|---|---:|---:|---:|---:|---|
| clean1 | 18 | 0 | 1.0 | 0 | none |
| clean2 | 18 | 0 | 1.0 | 0 | none |
| Harbor | 18 | 0 | 1.0 | 0 | none |
| nop | 0 | 1 | 0.0 | 0 | starter exception |
| standalone_bypass | 0 | 1 | 0.0 | 0 | starter exception |
| decoupled_or_static | 1 | 17 | 0.0 | 10 | rms, tail, volume, cycle, bend |
| strong_competent_baseline | 1 | 17 | 0.0 | 10 | rms, tail, volume, cycle, bend |
| calibrated_lk | 1 | 17 | 0.0 | 10 | volume, cycle, bend |

Nop leaves the starter untouched. Standalone phase correlation recovers a smoke translation through a separate function which the decoder never imports. Static fusion averages both GPU heads with fixed weights. The strong solver uses symmetric gradients, spacing-aware regularized local systems, conjugate gradients, patch votes and inverse correction. Calibrated LK adds a second comparison with paired intensity normalization. The gate measures these implementations only and cannot predict a future agent's success.
