# Role A engineering report, Round 1

## Scope

The task stays in T10_TDST on the CPU physics-robotics stack. The upstream checkout at eb1498abd13aa8ec31cc4bff036e99273739b4a1 and the original frozen encoder bytes are unchanged. PROVENANCE.md maps the study and software paths to the loader, calibration records, parameter maps, masked L1 normalization, resampling, ResNeSt-14d stages and two-logit head. This is a synthetic instrument bench. The two-sweep exposure dynamics, pickoff faults, persistence and known phantom physiology are engineering extensions. There are no patient measurements or clinical performance claims.

I read B-REPORT.md in full before editing. That report and B-STATUS.json refer to the archived round. I left the B and C reviews in place and preserved the earlier A files in round0/. The prior single-sweep task is in easy-pool/. The new tests are a working Role A verifier built on the prior independent suite. Role B still needs to review this round independently.

## Structural changes

* Both encoded planes belong to a single moving specimen. Each source column sees a different intermediate oxygen state. On the return sweep an uncertain vertical displacement precedes a different calibrated chromatic mixing kernel. Detector charge follows acquisition order and survives the turnaround. Readout faults cannot reset that charge. All three monitor strips share a spectral bias that is confounded with a real illumination mode.
* The solver must return the two endpoints in native coordinates. Haemoglobin can only move from the oxygenated to the deoxygenated pool. Total haemoglobin, scattering, attenuation and water are fixed site by site, including outside the mask. A 1e-7 absolute tolerance enforces the closed system. The full paired acquisition is available offline. The resource limits and physical conservation are enforced independently of accuracy.
* The fixed driver and both signatures are unchanged. The old strategy can process the arrays without adaptation. The tests check protected code before and after processing, input hashes, finite outputs, bounds, balance, permutation stability and driver budgets. There are six scalar errors, each tested pooled and locally in all six regimes. The response check runs the supplied encoder separately on both native endpoints, for 144 truth/estimate batches. The public smoke contains a tiny identity example only.
* The six regimes exercise turnaround memory with abrupt illumination, tracker slips, monitor faults, strong chromatic dispersion across fine vessels, heteroscedastic noise with hydrated patches and band loss, and simultaneous faults near the mask edge. Each uses twelve independently seeded pairs. Fine detail and response constrain smoothing. Exchange measures the change in saturation directly, while oxygen measures the absolute values.

## Reference and controls

The reference combines robust monitor regression, a preliminary spectral estimate of pickoff bias and a joint fit in detector counts. A compiled forward and adjoint operator propagates through the two mixing stencils, interpolation, shared illumination and detector recurrence. The optimizer fits midpoint tissue, local exchange, displacement and lamp corrections together using a robust loss with a decreasing scale. Correlated spatial derivatives regularize fine structures. The second method converts the midpoint and transfer to feasible native endpoints. No solver input contains latent fields, motion truth, seeds, class decisions or regime labels.

The private gradient check in a-controls/probe compares the detector loss to an independent NumPy computation and checks all three directional derivatives by centered finite differences on each regime. The maximum relative loss discrepancy is below 2e-15 and the derivative discrepancy below 1e-7. Both smoke modes passed. See logs/r1/final-adjoint/output.

* **r0_winner** comes from replay_winner.py. It replays the two reconstruction heredocs and the actual ordered patches from the winning rollout against the archived starter. Its three Python files are installed unmodified. The recovered implementation includes the Gaussian-process monitor estimate with jumps, coupled lamp elimination, empirical frequency prior, spatially adaptive regularizer and constrained output projection.
* **strong_competent_baseline** uses the same full dynamic count model, robust pickoff calibration, illumination refinement, transfer, priors and constraints. It estimates motion first by robust least squares on smoothed apparent total haemoglobin, tracker readings and a displacement curvature term. It then holds this registration fixed during the nonlinear radiometric fit.
* **decoupled_or_static** fits one stationary optical image to both sweeps while retaining motion, illumination fitting, persistence, mixing and the constrained output interface.
* **standalone_bypass** supplies an independent binary reader and writer, monitor estimate, spectral inversion and conservative endpoint projection. A separate execution produced valid arrays on six test pairs (logs/r1/standalone-check2/output). The official entry point rejects the missing hook implementations. **nop** leaves the starter untouched.


## Protocol and replay evidence

All logs below are under logs/r1/. The original trial replay scored 86/86 on the archived verifier. The largest absolute difference over every pooled and per-regime score versus the winning Harbor results was 3.64e-16. The unchanged reconstruction.py SHA-256 is c2c6d260dcf18f7562c09cde56e8ff94497e51c41b786787480ad6426dd72218. See replay_original/ and final-r0/. Even with balance and repeat-probe gates ignored, the old solver fails the new numerical limits.

The initial pilots used interim limits and smaller sets. Calibration used master seeds 810703 and 8135467. The task files and ceilings were frozen in frozen-r1.sha256 before drawing the additional validation master seed 547412100. Each full suite uses master + 100 × zero-based regime index + pair index. The fresh run changes only BASE_SEED in a private temporary copy. All anatomy, faults, spectra, motion and noise are regenerated. The repeats run in separate containers. Every full-precision pooled and per-regime score reproduced exactly. The reversed and renamed two-pair probe gave zero maximum absolute difference in all four runs.

The Docker build used bmebench-a-bme-194-scienceadvan-ai-powered-skin-spect:r1 from environment/ on linux/arm64. The runner run.sh uses disposable offline containers with two CPUs, four thread environment limits of 2, 4 GiB container memory and a separate 3 GiB driver RSS limit. Wall times include startup, installation, the verifier and teardown to the nearest second. The raw JSON carries the driver, repeat-probe and Python verifier times. The smallest timeout-to-runtime ratio over full runs, main drivers and repeat probes was 5.22×.

| Docker log | Passed | Reward | Wall s | Driver s | Peak MiB | Failed regimes | Pooled misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| final-dev | 52/52 | 1.0 | 115 | 63.00 | 856.9 | 0 | 0 |
| final-fresh | 52/52 | 1.0 | 113 | 58.02 | 858.1 | 0 | 0 |
| repeat-dev | 52/52 | 1.0 | 77 | 43.97 | 859.2 | 0 | 0 |
| repeat-fresh | 52/52 | 1.0 | 86 | 48.75 | 860.5 | 0 | 0 |
| final-r0 | 8/52 | 0.0 | 214 | 175.73 | 858.3 | 6 | 6 |
| final-strong_competent_baseline | 45/52 | 0.0 | 131 | 78.38 | 856.6 | 6 | 1 |
| final-decoupled_or_static | 14/52 | 0.0 | 75 | 43.71 | 858.5 | 6 | 6 |
| final-standalone_bypass | 1/3 | 0.0 | 2 | — | — | — | — |
| final-nop | 1/3 | 0.0 | 2 | — | — | — | — |

## Binding ceilings

Headroom is 100 × (1 − score / limit). The local column uses the maximum regime mean for each metric. Every regime must independently pass the same ceiling. The table reports rounded values. The verifier uses the unrounded data.

| Gate | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| pooled gain | 0.00090 | 0.00073605  | 18.22% | 0.00070843  | 21.29% |
| pooled spectrum | 0.00367 | 0.00296397  | 19.24% | 0.00292489  | 20.30% |
| pooled oxygen | 0.01865 | 0.01486470  | 20.30% | 0.01506533  | 19.22% |
| pooled exchange | 0.02125 | 0.01685269  | 20.69% | 0.01719236  | 19.09% |
| pooled detail | 0.01755 | 0.01417598  | 19.23% | 0.01410383  | 19.64% |
| pooled response | 0.01110 | 0.00900688  | 18.86% | 0.00901371  | 18.80% |
| worst gain | 0.00100 | 0.00081390 R03 | 18.61% | 0.00080370 R03 | 19.63% |
| worst spectrum | 0.00565 | 0.00464530 R04 | 17.78% | 0.00452999 R04 | 19.82% |
| worst oxygen | 0.02245 | 0.01791746 R04 | 20.19% | 0.01810152 R04 | 19.37% |
| worst exchange | 0.02290 | 0.01786522 R01 | 21.99% | 0.01926130 R04 | 15.89% |
| worst detail | 0.02420 | 0.01976780 R04 | 18.31% | 0.01906792 R04 | 21.21% |
| worst response | 0.01735 | 0.01441156 R04 | 16.94% | 0.01438553 R04 | 17.09% |

## Numerical discrimination

The strong baseline met all non-accuracy gates and five of six pooled targets. Its specimen illumination errors exceeded the local gain ceiling in every regime. The static fit cannot reproduce the endpoint change. For the archived winner the main balance gate and the probe's balance check both reject its independently reconstructed maps. The six pooled scores and all regime scores are still computed from the main output.

| Run and regime | Gain | Spectrum | Oxygen | Exchange | Detail | Response |
|---|---:|---:|---:|---:|---:|---:|
| Dev R01_turnaround | 0.0007544 | 0.0025840 | 0.0146960 | 0.0178652 | 0.0130490 | 0.0078493 |
| Dev R02_tracking_slip | 0.0007345 | 0.0023673 | 0.0135573 | 0.0163612 | 0.0122488 | 0.0069083 |
| Dev R03_monitor_dropout | 0.0008139 | 0.0025970 | 0.0145648 | 0.0177235 | 0.0131077 | 0.0077488 |
| Dev R04_dispersion | 0.0006884 | 0.0046453 | 0.0179175 | 0.0174756 | 0.0197678 | 0.0144116 |
| Dev R05_diffusion | 0.0006858 | 0.0029617 | 0.0144980 | 0.0170008 | 0.0139596 | 0.0089688 |
| Dev R06_combined | 0.0007393 | 0.0026286 | 0.0139546 | 0.0146898 | 0.0129229 | 0.0081545 |
| Dev pooled | 0.0007361 | 0.0029640 | 0.0148647 | 0.0168527 | 0.0141760 | 0.0090069 |
| Fresh R01_turnaround | 0.0007043 | 0.0024766 | 0.0135254 | 0.0154156 | 0.0123159 | 0.0076486 |
| Fresh R02_tracking_slip | 0.0006317 | 0.0023667 | 0.0140114 | 0.0171190 | 0.0122894 | 0.0068732 |
| Fresh R03_monitor_dropout | 0.0008037 | 0.0025893 | 0.0146594 | 0.0178168 | 0.0131335 | 0.0078274 |
| Fresh R04_dispersion | 0.0007088 | 0.0045300 | 0.0181015 | 0.0192613 | 0.0190679 | 0.0143855 |
| Fresh R05_diffusion | 0.0006980 | 0.0028653 | 0.0156894 | 0.0179185 | 0.0143621 | 0.0090505 |
| Fresh R06_combined | 0.0007040 | 0.0027215 | 0.0144049 | 0.0156229 | 0.0134542 | 0.0082969 |
| Fresh pooled | 0.0007084 | 0.0029249 | 0.0150653 | 0.0171924 | 0.0141038 | 0.0090137 |
| r0_winner R01_turnaround | 0.0187262 | 0.0299854 | 0.1097403 | 0.1855394 | 0.0568608 | 0.0973611 |
| r0_winner R02_tracking_slip | 0.0135898 | 0.0213341 | 0.0734272 | 0.1247656 | 0.0398514 | 0.0743715 |
| r0_winner R03_monitor_dropout | 0.0177422 | 0.0208599 | 0.0738908 | 0.1278011 | 0.0417834 | 0.0720759 |
| r0_winner R04_dispersion | 0.0147829 | 0.0194003 | 0.0707096 | 0.1163617 | 0.0419207 | 0.0676654 |
| r0_winner R05_diffusion | 0.0156791 | 0.0206860 | 0.0819139 | 0.1407443 | 0.0395769 | 0.0734892 |
| r0_winner R06_combined | 0.0180834 | 0.0282797 | 0.0973929 | 0.1602936 | 0.0602400 | 0.0939300 |
| r0_winner pooled | 0.0164339 | 0.0234242 | 0.0845125 | 0.1425843 | 0.0467055 | 0.0798155 |
| strong_competent_baseline R01_turnaround | 0.0016793 | 0.0028767 | 0.0154398 | 0.0188028 | 0.0140112 | 0.0088244 |
| strong_competent_baseline R02_tracking_slip | 0.0015211 | 0.0036238 | 0.0170833 | 0.0200969 | 0.0171760 | 0.0100529 |
| strong_competent_baseline R03_monitor_dropout | 0.0021086 | 0.0028454 | 0.0152985 | 0.0187672 | 0.0138689 | 0.0085878 |
| strong_competent_baseline R04_dispersion | 0.0022823 | 0.0047618 | 0.0189905 | 0.0201857 | 0.0200909 | 0.0148350 |
| strong_competent_baseline R05_diffusion | 0.0027316 | 0.0032530 | 0.0161139 | 0.0186939 | 0.0150854 | 0.0098358 |
| strong_competent_baseline R06_combined | 0.0019069 | 0.0037965 | 0.0171934 | 0.0185527 | 0.0167694 | 0.0114930 |
| strong_competent_baseline pooled | 0.0020383 | 0.0035262 | 0.0166866 | 0.0191832 | 0.0161670 | 0.0106048 |
| decoupled_or_static R01_turnaround | 0.0025692 | 0.0076328 | 0.0962475 | 0.1867005 | 0.0187629 | 0.0393786 |
| decoupled_or_static R02_tracking_slip | 0.0026620 | 0.0074953 | 0.0945883 | 0.1844132 | 0.0178700 | 0.0376726 |
| decoupled_or_static R03_monitor_dropout | 0.0033299 | 0.0077574 | 0.0956005 | 0.1842774 | 0.0208078 | 0.0375972 |
| decoupled_or_static R04_dispersion | 0.0013918 | 0.0085205 | 0.0934830 | 0.1815298 | 0.0242688 | 0.0396684 |
| decoupled_or_static R05_diffusion | 0.0027464 | 0.0076690 | 0.0962223 | 0.1879223 | 0.0172163 | 0.0405290 |
| decoupled_or_static R06_combined | 0.0036081 | 0.0083324 | 0.0895507 | 0.1684166 | 0.0246029 | 0.0406673 |
| decoupled_or_static pooled | 0.0027179 | 0.0079012 | 0.0942820 | 0.1822100 | 0.0205881 | 0.0392522 |

## Handoff

audit.py checks the entire task including model bytes and generates the twelve-file public manifest. The institutional MIT notice and upstream API identifiers remain intact. No study title, author names, paper IDs, checkout URLs, usernames or host paths were found. The public smoke contains no hidden distributions. certify_r1.py checks hashes, control outcomes, archived numerical reproduction, published ceilings, accuracy margins, repeat agreement and timeout ratios. The verification evidence is from local Docker runs. No new frontier solver evaluation or Role B approval is claimed.
