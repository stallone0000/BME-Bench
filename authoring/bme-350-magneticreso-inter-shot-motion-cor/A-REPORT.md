# Round 0 engineering report

## Fit and actual execution

The pinned MIT source has a complete multicoil imaging engine. See PROVENANCE.md for section and source mapping. No prior B or C report existed. The task uses the repository's actual centered FFT, sampling, sensitivity and motion operators. The starter has the original trilinear bug. It interchanges the x and z extents and strides, and discards partial boundary cells. The oracle repairs all three issues in place and extends ASL in the existing package. The grader checks the three immutable core files by SHA-256, exercises the pull on three complex fields including a noncubic identity, and checks the physical prediction on every scan against a separate SciPy grid-constant interpolator and unitary FFT. The only solver measurement is the upstream SenseOP.adj result. Both re-encoded contrasts use MotionCompensatedSenseOP.fwd. The fixed entry point and original broken sparse operator make an unintegrated program fail even before clinical quality scoring.

Each scan is one tag/control pair, with eight receive channels and eight shots. The phantom has a spatially varying cortex, deep tissue, ventricles, partial volume, local perfusion excursions, complex sensitivities, additive thermal noise and unknown scanner phase ramps. Six motion families (ramp, step, oscillation, alternation, transient and irregular sweep) are each used twice under different acquisition and noise conditions. Both R=4 lattices and both loop orders occur. tests/phantom.py defines the 12 profiles. The first acquisition anchors all degrees of freedom. Reduced resolution, supplied sensitivity maps, trilinear sampling, phase-referenced real images and the added phase gradients are engineering choices for this benchmark. It does not estimate clinical blood flow or reproduce the in vivo study.

## Inference and discrimination

The oracle exploits the periodic Fourier mask PSF to form sparse coil normal matrices. Regularized shot inversion yields complex navigators. Registration estimates six rigid coordinates and four phase parameters at two resolutions, allowing transient contrast gain. A joint linearization updates the common anatomy, half difference and seven free scanner states. Active support is refined after an initial expansion. Each scan supplies its own contrast regression over estimated intensity, tissue depth and position. Marginalizing its coefficients leaves a spatial penalty with a low-rank correction. Column-scaled CG solves the coupled system. No seed or profile identifiers enter the solver.

Early calibration found that an alternating inverse with a constant contrast ratio matched the initial reference. We increased the variation in alias conditioning, improved support inference for both solvers, and developed the adaptive tissue model above. The final strong control shares the exact PSF blocks, navigator registration, sparse geometry, support expansion and scanner phase model. It alternates four regularized two-contrast inversions with up to four Gauss-Newton steps per free shot per update. The contrast prior penalizes departures from a proportional difference and their spatial gradients. It achieves good structural fidelity and encoding consistency while missing tissue-specific perfusion. No agent trial was run. These are mechanical controls, not a measured frontier-model failure rate.

## Oracle results

The 48 development scans use seeds 4392, 2465, 59192 and 109062 crossed with the profiles. After freezing the solver and limits, an independent 48 scans used 895412, 360741, 231904 and 673213 with the same physical profile definitions. Only the verifier seed list changes. The paired runs match exactly on all 12 five-dimensional regime rows, pooled means and maxima. The margin is 100 × (limit − error) / limit. The regime row shows the largest of the 12 means on that axis. All displayed numbers are rounded. Full precision is in evidence/.

| Axis | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Image pair | pooled | 0.0081 | 0.0065412202 | 19.24% | 0.0065754688 | 18.82% |
| Image pair | worst | 0.01055 | 0.0086495484 | 18.01% | 0.0081485647 | 22.76% |
| Perfusion | pooled | 0.176 | 0.1421662 | 19.22% | 0.14379751 | 18.30% |
| Perfusion | worst | 0.19 | 0.15254997 | 19.71% | 0.15428156 | 18.80% |
| Perfusion edges | pooled | 0.31 | 0.25044224 | 19.21% | 0.25483099 | 17.80% |
| Perfusion edges | worst | 0.336 | 0.27133835 | 19.24% | 0.26831722 | 20.14% |
| Clean encoding | pooled | 0.0048 | 0.0038666077 | 19.45% | 0.0038971304 | 18.81% |
| Clean encoding | worst | 0.00545 | 0.0043652557 | 19.90% | 0.0042596479 | 21.84% |
| Motion RMS | pooled | 0.00596 | 0.0047819292 | 19.77% | 0.0047811659 | 19.78% |
| Motion RMS | worst | 0.0071 | 0.0055998063 | 21.13% | 0.0058854232 | 17.11% |

Discrete locks have zero tolerance for failed cases. Each run passed 3/3 sparse pull probes, 48/48 shape, finite, range and anchor checks and 48/48 independent encoding checks. Both suites passed 5/5 pooled and 60/60 local inequalities. No timing score is used.

| Run | Reward | Verifier seconds | 600 s / time | Cgroup peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 17.113 | 35.06× | 180.27 |
| dev2 | 1.0 | 17.519 | 34.25× | 182.84 |
| fresh1 | 1.0 | 18.159 | 33.04× | 179.29 |
| fresh2 | 1.0 | 18.006 | 33.32× | 183.21 |

## Development controls

| Control | Reward | Pair | Perfusion | Edges | Encoding | Motion | Regimes failing |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | pull failed first |
| standalone_bypass | 0.0 | — | — | — | — | — | pull failed first |
| decoupled_or_static | 0.0 | 0.302416609 | 12.6403966 | 15.9987839 | 0.351357017 | 0.829829058 | 12/12 |
| strong_competent_baseline | 0.0 | 0.00690689227 | 0.246375215 | 0.390661951 | 0.00421778995 | 0.00647385504 | 12/12 |

The first two controls fail the identity pull. The bypass supplies an independent Fourier/coil-combination program outside the required path. The static control repairs the matrix and combines all shots by contrast with zero motion and drift. The strong control exceeds both perfusion limits in every regime and fails three pooled limits. Its per-regime measurements follow.

| Profile | Pair | Perfusion | Edges | Encoding | Motion |
|---|---:|---:|---:|---:|---:|
| 0 | 0.00587896066 | 0.228658599 | 0.387759958 | 0.00368656191 | 0.00554092222 |
| 1 | 0.00528836739 | 0.229200894 | 0.376322787 | 0.00377899684 | 0.00753038401 |
| 2 | 0.00687214323 | 0.242181437 | 0.384594549 | 0.00397647589 | 0.00507488108 |
| 3 | 0.00821910798 | 0.255130848 | 0.405882214 | 0.00444259686 | 0.00575928594 |
| 4 | 0.00573052812 | 0.242672749 | 0.378489526 | 0.00405471505 | 0.00638899068 |
| 5 | 0.00779752995 | 0.263510638 | 0.392620402 | 0.00452338066 | 0.00675668543 |
| 6 | 0.00661328846 | 0.249925144 | 0.400732193 | 0.0044582865 | 0.00627486517 |
| 7 | 0.00638320097 | 0.239822596 | 0.383769702 | 0.00385874891 | 0.00806644705 |
| 8 | 0.00888281871 | 0.251756572 | 0.393971259 | 0.00447670233 | 0.00732797743 |
| 9 | 0.00631684016 | 0.239244697 | 0.394794483 | 0.00423000797 | 0.00627025038 |
| 10 | 0.00738019323 | 0.247844695 | 0.386911901 | 0.00440729066 | 0.0060394342 |
| 11 | 0.00751972837 | 0.266553706 | 0.402094437 | 0.00471971577 | 0.00665613691 |

## Reproduction and scope

Harbor 0.28.0 parsed the task with two CPUs, 4096 MB, 8192 MB storage, no GPU and the in-container verifier. Validation used the prescribed dev tag built from environment/ and clean offline Docker containers with a stricter 3 GiB cgroup limit including swap, two CPUs and the four thread limits. The image retains root. Candidate Python runs separately without privileges. The verifier reads only arrays from that process. The reference and verifier are outside the image context. One interface fixture was exercised before and after repair. No full Harbor agent job was launched.

After rebuilding the specified tag, run ./validate dev1 dev2 fresh1 fresh2 and ./validate nop standalone_bypass decoupled_or_static strong_competent_baseline from this directory. The run wrapper uses --rm and a distinct sql- container name. See evidence/ for the captured logs, audit for the public-file check and PUBLIC-HANDOFF.md for hashes.
