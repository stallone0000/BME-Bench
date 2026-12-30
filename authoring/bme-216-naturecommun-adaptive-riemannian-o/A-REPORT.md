# Role A engineering report

## Scope and integration

This is a 3D two-stain microscopy registration task. The paper's expansion microscopy experiment motivates the combination of gel distortion, anisotropy and stain loss. The synthetic data model uses clamped smooth flows integrated by six squarings, textured cell bodies, laminar modulation, puncta and elongated fibers, independent exposures, local dropout, depth attenuation, blur and signal-dependent noise. The 12 rows in the private generator cross changes in shear, axial motion, correlation length, shape, stain loss and image quality. Each row has four independent pairs. No clinical data or models are used. This is a numerical benchmark with a discrete orientation test. Passing it does not establish a continuous diffeomorphism or validate a clinical device.

The supplied registration class comes from the official 3D loss module documented in PROVENANCE.md. Its scale hooks select the local windows, and every measurement executes its forward path and custom autograd backward. The optional compiled kernel has been replaced by a native signed-correlation backend with a symmetric box adjoint. The GPU driver verifies the source digests of the fixed module prefix and sensor, then requests 88 successive field updates and a reverse field from the extended class. This makes 4,224 live GPU differentiations per suite. The worker receives paired volumes without reference displacements. A separate parent retains the truth and scores completed outputs in double precision. Both the native derivative and the iterative solver run on GB10. The class stays on the execution path even if an independent command-line solver exists in the workspace.

The reference uses the paper's Jacobian-free Eulerian direction, adaptive first and second moments, bounded right composition and a trilinear scale transition. It resets moments at each level. Task-specific additions include anisotropic Dirichlet heat filters, a second-order correction for transfer blur and a damped inverse with a residual correction for the opposite composition order. The forward and reverse maps must satisfy both volume-ratio bounds at all eight corners of every cell. The acquisition budget, component-wise boundary tolerance, per-step motion bound and full-field inverse requirement are hard checks, with no partial credit. The contract gives exact coordinate, extension, differentiation, interpolation, padding, precision, aggregation and percentile conventions. Fixed inputs and outputs are checked on a single 9-cubed smoke. A private analytic test checks the metric implementation on constant, affine, shear and orientation-reversing fields.

## Calibration and blind check

Earlier two-replicate trials tested several smoothing scales, extrapolation corrections and baseline rates. The development suite uses seed base 180914. A four-replicate pilot at 39142086 was used during calibration. After choosing all limits, the independent suite used base 83167301. The generator adds 103 times the row number and a replicate offset. The reference does not consume these identifiers. Both final suites use the same numerical implementation. The manual launch disables networking, restricts CPU and thread pools to two, assigns the GPU and runs a disposable instance of the designated image. The Harbor task model loaded successfully, and the authorized compose overlay validated when merged with a main image.

## Controls

* The unedited class returns identity motion. It passes topology and round-trip checks alone.
* The standalone bypass installs a separate SimpleITK diffeomorphic demons solver with inversion. A tiny pair exercises that executable. The engine remains untouched, so its real scores must equal the unedited result.
* The single-level method uses a smoothed, normalized native-resolution descent and a first-order reverse approximation.
* The strong baseline uses all levels, tunable spatial pooling both before and after bias-corrected adaptive moment normalization, spacing-dependent axial scaling, step decay, boundary taper, a diffusion penalty and an explicit update cap. It projects late forward and reverse iterates with eight-corner tests and smoothing. Its damped fixed-point inverse also corrects the reverse cycle. The initial and tuned variants were tested before adding the safety projection. All controls and the installation helper are under a-controls/.

## Discrete checks and implementation evidence

The true corner determinant ranges were [0.184684, 5.104685] on development and [0.185124, 4.626683] on the independent suite. All 96 reference fields had positive centered determinants. The returned fields are tested against [0.05, 6] at all corners of all cells. On each passing run, all 4,224 changes stayed within 0.65001 current voxels, all 4,272 outputs were finite CUDA float32 fields with the required shape and face component magnitudes ≤ 1e−5, and no tested cell violated either bound. The binary gate requires zero violations. The separate analytic metric checks passed on identity, translation, dilation, shear and reflection. The public smoke passed before and after installation. The assigned task name must stay outside the solver's view.


## Reference repeatability and resource measurements

| Run | Reward | Seconds | 600 s ratio | Cgroup MiB | CUDA reserved MiB | Cell min | Cell max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 35.739 | 16.8 | 1389.4 | 72.0 | 0.19891427 | 5.02090191 |
| dev2 | 1.0 | 32.247 | 18.6 | 1389.6 | 72.0 | 0.19891427 | 5.02090191 |
| fresh1 | 1.0 | 27.544 | 21.8 | 1388.7 | 72.0 | 0.1960799 | 5.08100983 |
| fresh2 | 1.0 | 28.485 | 21.1 | 1389.0 | 72.0 | 0.1960799 | 5.08100983 |

Both repeats agree on all logged per-pair values and unrounded pooled and worst results within each suite. CUDA memory is the PyTorch allocator peak reserve. The cgroup peak is measured separately, including the generator and scoring process. These are unified memory, so adding both is conservative for shared allocations. The manual container had a hard 3 GiB memory and swap limit. Only the allocator figure is a direct GPU allocation measurement.

## Continuous gates

A and B measure mean and tail localization error in µm. C measures log volume error, D measures strain error and E measures round-trip RMS in µm. Headroom is 100 × (ceiling − observed) / ceiling. Worst denotes the largest of the twelve four-pair means separately on each metric.

| Scope | Axis | Limit | Development | Margin | Independent | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | A | 0.0298 | 0.02432054 | 18.39% | 0.02462049 | 17.38% |
| Pooled | B | 0.0625 | 0.05120398 | 18.07% | 0.05140345 | 17.75% |
| Pooled | C | 0.043 | 0.03498631 | 18.64% | 0.03564093 | 17.11% |
| Pooled | D | 0.081 | 0.06636660 | 18.07% | 0.06679718 | 17.53% |
| Pooled | E | 0.00336 | 0.00272261 | 18.97% | 0.00276512 | 17.70% |
| Worst | A | 0.038 | 0.03054229 | 19.63% | 0.03218050 | 15.31% |
| Worst | B | 0.082 | 0.06681364 | 18.52% | 0.06729337 | 17.93% |
| Worst | C | 0.053 | 0.04301046 | 18.85% | 0.04416624 | 16.67% |
| Worst | D | 0.11 | 0.09103213 | 17.24% | 0.09085584 | 17.40% |
| Worst | E | 0.00425 | 0.00346354 | 18.51% | 0.00343259 | 19.23% |

## Mechanical controls on the development suite

Every control ran through the same private verifier in a new container. Letters under pooled failures refer to the table above. The topology column covers both output maps.

| Control | Reward | Pooled failures | Regimes failing ≥2 caps | Topology | Seconds |
| --- | --- | --- | --- | --- | --- |
| nop | 0.0 | ABCD | 12 | True | 27.01 |
| standalone_bypass | 0.0 | ABCD | 12 | True | 19.41 |
| decoupled_or_static | 0.0 | ABCDE | 12 | False | 24.83 |
| strong_competent_baseline | 0.0 | ABCDE | 10 | True | 24.08 |

| Control | A | B | C | D | E | Min det | Max det |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.36088123 | 0.76653389 | 0.20374603 | 0.38117868 | 0.00000000 | 1.0 | 1.0 |
| standalone_bypass | 0.36088123 | 0.76653389 | 0.20374603 | 0.38117868 | 0.00000000 | 1.0 | 1.0 |
| decoupled_or_static | 0.07079897 | 0.17126958 | 0.25500893 | 0.31075752 | 0.12116469 | -19.05920172 | 25.18636891 |
| strong_competent_baseline | 0.03430479 | 0.07087288 | 0.06218161 | 0.11273744 | 0.00476925 | 0.09680739 | 5.66265453 |

### Strong solver by regime

Numbers are the four-pair means. Letters identify violations of the individual regime limits.

| Regime | A | B | C | D | E | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02222176 | 0.04285289 | 0.04444833 | 0.07704966 | 0.00342460 | — |
| 1 | 0.03359062 | 0.07090319 | 0.05812799 | 0.10700837 | 0.00525923 | CE |
| 2 | 0.03409400 | 0.06962965 | 0.06260018 | 0.11016824 | 0.00451019 | CDE |
| 3 | 0.03175638 | 0.06248276 | 0.06004559 | 0.10826113 | 0.00429471 | CE |
| 4 | 0.03895291 | 0.08410178 | 0.06757750 | 0.13186756 | 0.00539896 | ABCDE |
| 5 | 0.02880295 | 0.05963997 | 0.05311733 | 0.09208420 | 0.00408380 | C |
| 6 | 0.03536199 | 0.07295815 | 0.07280768 | 0.11981584 | 0.00582269 | CDE |
| 7 | 0.03980924 | 0.08408201 | 0.06584044 | 0.12619115 | 0.00489993 | ABCDE |
| 8 | 0.03888835 | 0.08029713 | 0.06568642 | 0.12259903 | 0.00473155 | ACDE |
| 9 | 0.03457840 | 0.07104631 | 0.07007009 | 0.11953874 | 0.00495402 | CDE |
| 10 | 0.03605408 | 0.07579316 | 0.05966868 | 0.11936065 | 0.00510005 | CDE |
| 11 | 0.03754681 | 0.07668751 | 0.06618908 | 0.11890470 | 0.00475128 | CDE |

The raw logs in `runs/` retain all per-pair scores. The first command of `trial` installs the named control or runs the oracle. For the independent suite the same verifier function receives only a different base seed. The `run` helper sets the Docker limits and read-only mounts. Rebuild the designated tag from the environment directory before reproducing. These are measured numerical control results. No live frontier agent has been evaluated.

