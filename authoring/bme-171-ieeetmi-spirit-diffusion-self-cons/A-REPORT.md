# Round 0 engineering report

## Scope and fit

The benchmark exercises a deterministic reverse-time solver for multi-channel accelerated MRI. The offline path is the public repository's calibrated coil physics and discrete probability-flow branch. The specified imaging base runs the small NumPy/SciPy kernels on ARM64 CPU without GPU reservation, weights, training, network, proprietary libraries or clinical records. See PROVENANCE.md for the citation and mapping. The evaluation concerns reconstruction fidelity in simulation. It makes no clinical performance claim.

Each of 12 acquisition profiles has eight separately seeded planes. The generator integrates a subpixel phantom with ventricular boundaries, tissue compartments, suppressed lumens, eccentric wall thickening and finite resolution. Six or eight compressed receivers have different complex spatial responses. The object phase varies spatially. The prescan has smooth relative amplitude and phase errors. A fully observed reference square anchors undersampled variable-density phase encodes acquired in segments with uncertain translations and phase. The forward simulation adds independent thermal noise to each quadrature. Two-dimensional phase-encoding masks model data after readout inversion.

The profiles in tests/phantom.py combine contrast, receiver diversity, map mismatch, noise, motion-monitor uncertainty, phase curvature, mask anisotropy and wall width. The score simultaneously penalizes intensity error, unsupported spectral error, wall gradient error, quadrature leakage and re-encoding disagreement. The last axis competes with denoising and phase fidelity. Pooled error and the worst of the 12 regime means must both pass. All 96 planes must finish the interlocked calibration and 56 updates.

## Execution evidence

* src/calibrate.py includes upstream valid-window construction, complex normal equations, per-coil center exclusion, ridge fits, forward, adjoint and image-domain normal. utils.py includes the centered unitary transform pair and the complex receiver projector. sde_lib.py runs the discretized reverse drift and twice-projected conditioning. Only the two marked extension regions are editable. tests/grade.py verifies the fixed code digests and stages only these modules and utils.py. A separate numerical process receives one acquisition at a time and transfers raw arrays. The parent evaluates against private truth without importing candidate code. This is interface isolation, not a security boundary against a malicious root user.
* operators.py compared the calibrated symbol to an explicit sum of shifted multi-coil data (relative error 4.77e-16). The adjoint identity error was 6.78e-15, the normal error 6.15e-16 and the projector idempotence error 2.09e-16. Removing the normal in a separate diagnostic changed the reference coil image by 1.24% in relative norm, and the starter by 20.85%. See logs/operators.log and logs/op_ref.log.
* The reference fits smooth complex field corrections with circular phase updates, order-dependent regularization and finite ACS support correction. It initializes shot parameters with a bounded joint projected-energy fit and updates them from the current spectrum using per-shot normal matrices. The analytic score uses a positive latent image, finite-resolution blur, reweighted gradient shrinkage with warm-started dual variables, momentum and quadrature correction. The fixed reverse operator supplies calibrated drift, map projection and measured-data feedback. The result is the final multi-coil iterate. The oracle never sees latent anatomy or true poses.
* The single public smoke checks signatures and types. Both starter and reference passed it. Running solve.sh twice on the same workspace gave the same two file hashes. The contract fixes coordinates, Fourier sign, scale, boundaries, ramp sign, reference row, call order, denominator masks, difference origins, averaging and inclusive comparisons. No causal clock, temporal interpolation or ranking applies.

## Calibration and reproducibility

The first additional calibration seed 620319 exposed a 9.52% worst-phase margin against the provisional 0.008 limit. Increased regularization of high spatial orders brought its worst phase error from 0.00723841 to 0.00660231. After calibrating, the held-out run used new seed 93742811. Only the seed changes in fresh/grade.py. All final runs used the same locked source and limits. The table reports unrounded comparisons with displayed values rounded for reading. Headroom is 100 × (limit − measured error) / limit. Worst means the largest profile mean on that axis.

| Lock | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | Foreground | 0.0668 | 0.05424937 | 18.79% | 0.05456247 | 18.32% |
| mean | Missing spectrum | 0.219 | 0.17792855 | 18.75% | 0.17864026 | 18.43% |
| mean | Wall detail | 0.26 | 0.21092316 | 18.88% | 0.21075661 | 18.94% |
| mean | Phase quadrature | 0.0064 | 0.00531346 | 16.98% | 0.00531300 | 16.98% |
| mean | Acquisition | 0.0359 | 0.02919457 | 18.68% | 0.02924737 | 18.53% |
| worst | Foreground | 0.0803 | 0.06527685 | 18.71% | 0.06448681 | 19.69% |
| worst | Missing spectrum | 0.254 | 0.20599811 | 18.90% | 0.20098388 | 20.87% |
| worst | Wall detail | 0.326 | 0.26998934 | 17.18% | 0.25928165 | 20.47% |
| worst | Phase quadrature | 0.00815 | 0.00669540 | 17.85% | 0.00680311 | 16.53% |
| worst | Acquisition | 0.056 | 0.04571146 | 18.37% | 0.04570156 | 18.39% |

Hard checks are pass/fail. Each reference run passed 96/96 map normalizations, all 5,376 finite score and bounded pose checks, 5,376 finite amplitude-limited state checks, the exact zero reference row throughout and all 60 regime inequalities. There is no tolerance-based partial reward for these invariants.

| Run | Seed | Reward | Seconds | Peak MiB | Output SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| oracle_dev1 | 17111 | 1.0 | 51.115 | 126.52 | 90e76cd645e845a6 |
| oracle_dev2 | 17111 | 1.0 | 47.787 | 127.38 | 90e76cd645e845a6 |
| oracle_fresh1 | 93742811 | 1.0 | 55.318 | 126.32 | 6c7bb3827f3cbeec |
| oracle_fresh2 | 93742811 | 1.0 | 59.57 | 128.45 | 6c7bb3827f3cbeec |
| nop | 17111 | 0.0 | 35.877 | 100.43 | 04107b293bc2dbb0 |
| standalone_bypass | 17111 | 0.0 | 27.16 | 100.14 | 04107b293bc2dbb0 |
| decoupled_or_static | 17111 | 0.0 | 30.012 | 97.71 | 142afa584280c6e9 |
| strong_competent_baseline | 17111 | 0.0 | 58.584 | 127.60 | 119f5b38a0de28e4 |

Full output SHA-256 values and every regime error match within each pair of runs. See logs/<run>.log for raw values and cgroup memory. The slowest oracle took 59.570 s, giving 10.07× at the Harbor timeout and 9.57× at the inner guard. GPU allocation was zero. Peak is cgroup memory.peak measured in each disposable container after verification. The largest observed peak over all eight runs was 128.45 MiB.

## Negative controls

The nop ran the starter. The standalone control installed a working sensitivity-encoded CG solver outside the integration points and exercised it on the smoke data. Its hidden outputs were bit-identical to the starter. The static solver used ACS ratio maps, fixed monitor poses and scale-dependent quadratic shrinkage. The strong solver used smoothed prescan-relative receiver fits, a joint bounded L-BFGS fit for all segment phases and shifts, iterative shot refinement with full 3×3 systems, and accelerated complex TV with eight dual iterations per step and a noise-dependent schedule. It completed the entire numerical protocol and improved the pooled measurement fit over the reference. It failed four pooled axes, at least one ceiling in all 12 regimes and two or more ceilings in 10 regimes.

| Control | Foreground | Spectrum | Wall | Phase | Acquisition | Failed pooled axes | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.1749519 | 0.7288820 | 0.6242520 | 0.0946964 | 0.0369222 | 5 | 12 | 0.0 |
| standalone_bypass | 0.1749519 | 0.7288820 | 0.6242520 | 0.0946964 | 0.0369222 | 5 | 12 | 0.0 |
| decoupled_or_static | 0.1791263 | 0.7617545 | 0.6285605 | 0.0960401 | 0.0381315 | 5 | 12 | 0.0 |
| strong_competent_baseline | 0.0759510 | 0.2765836 | 0.3098222 | 0.0277909 | 0.0270422 | 4 | 10 | 0.0 |

### Strong control by regime

| Profile | Foreground | Spectrum | Wall | Phase | Acquisition | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.0568057 | 0.2012354 | 0.2095022 | 0.0234254 | 0.0261884 | Phase quadrature |
| 1 | 0.0521667 | 0.2296918 | 0.2513852 | 0.0199290 | 0.0174211 | Phase quadrature |
| 2 | 0.0789265 | 0.2648716 | 0.2841623 | 0.0296301 | 0.0278528 | Missing spectrum, Phase quadrature |
| 3 | 0.0847037 | 0.2821802 | 0.2984111 | 0.0320690 | 0.0378833 | Foreground, Missing spectrum, Phase quadrature |
| 4 | 0.0790759 | 0.2849343 | 0.3137744 | 0.0278267 | 0.0225993 | Missing spectrum, Phase quadrature |
| 5 | 0.0631256 | 0.2619507 | 0.3122779 | 0.0237625 | 0.0235349 | Missing spectrum, Phase quadrature |
| 6 | 0.0780603 | 0.3120127 | 0.3396970 | 0.0271479 | 0.0192618 | Missing spectrum, Wall detail, Phase quadrature |
| 7 | 0.0789083 | 0.2783485 | 0.3149623 | 0.0302590 | 0.0432241 | Missing spectrum, Phase quadrature |
| 8 | 0.1022141 | 0.3394308 | 0.3934191 | 0.0332512 | 0.0224000 | Foreground, Missing spectrum, Wall detail, Phase quadrature |
| 9 | 0.0778493 | 0.2657395 | 0.3042973 | 0.0289332 | 0.0249220 | Missing spectrum, Phase quadrature |
| 10 | 0.0844710 | 0.2914544 | 0.3344935 | 0.0306527 | 0.0374772 | Foreground, Missing spectrum, Wall detail, Phase quadrature |
| 11 | 0.0751052 | 0.3071529 | 0.3614843 | 0.0266038 | 0.0217417 | Missing spectrum, Wall detail, Phase quadrature |

## Reproduction

Build the environment with network disabled and the authorized development tag. From this authoring directory run ./run.sh with any run name in the timing table. The wrapper applies --rm, --network none, two CPUs, a 2800 MiB cgroup cap, read-only solution/control and test mounts, and the actual tests/test.sh entry point. The dev image is disposable. No Harbor model trial was used as evidence. These controls measure discrimination against the implemented solvers and cannot guarantee a particular agent outcome.
