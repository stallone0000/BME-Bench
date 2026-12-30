# Independent GPU verification

**Needs Role A repair.** Both brain-bias pairs exceed the per-pair bending limit. The remaining 14 pairs and all five means pass. The reference maps themselves satisfy every limit. Improve the oracle's smoothness under spatial gain changes while preserving correspondence and cycle accuracy.

## Independence and execution

I inspected only the public handoff and build files before design. All 11 public SHA-256 values matched. No provenance or host leaks were found. The authorized arm64 image retains root. The local CUDA matcher, spatial transformer, velocity integrator and projection/head interfaces correspond to the upstream models_cuda.py and modet kernel. I preserved the prior verifier unread and froze the independent suite in b-controls/independent/frozen.sha256 before oracle access.

Harbor 0.28.0 ran both Docker jobs on the GB10. Both had zero exceptions. Oracle verification took 8.844628 s and nop took 5.120137 s. The 600 s timeout is 67.8 times oracle duration. The worker has 510 s within a 575 s grading deadline. The host CLI logged an optional cost-map lookup failure and used its local backup. Grading uses no network.

Each run hashes the decoder, operators, CUDA source and installed library. A fresh isolated Python process gets only image arrays and spacing as inputs. It calls register with the zero-mode replay and version checks enabled and counts native calls. The parent regenerates targets, rejects malformed field lengths and nonfinite values, and scores in float64. The checks detect ordinary bypasses. Root in a shared container prevents a guarantee against malicious runtime tampering.

## Hidden workloads

Six regimes contribute two pairs each, covering oblique brain motion, breathing, nonlinear MR response, CT streaks, spatial MR bias and a focal abdominal lesion. Four singleton regimes cover a 16-slice slab, increased CT noise, shear and small displacement. Crops span 16 to 56, pitches 0.8 to 2.2 mm. Each pair contributes 1/16 to each mean. All pair limits are mandatory.

Fixed seeds drive compartment texture and noise. Motion combines translation, shear and nonlinear expansion and contraction. Both acquisitions invert maps from a common material frame to below 1e-9 voxel residual. The bias pair multiplies intensity by 1 ± 0.064(x+yz) in normalized coordinates. Reference-only checks passed all 16 pairs with minimum determinant above 0.96. A synthetic boundary fold produced determinant −1 and opposite constant translations gave zero errors.

The grader pools both directions on truth-defined tissue and six-neighbor interface masks. It tests full-grid Jacobians, border-replicated trilinear round trips and equally weighted direction/axis bending. Invalid scans are outside the contract. There are 16 pair checks, one combined mean check and one memory check. An early execution rejection records one failed check.

## Discrimination

| Run | Pass | Fail | Failed regimes | Reward |
|---|---:|---:|---:|---:|
| oracle Harbor | 16 | 2 | 1 | 0.0 |
| nop Harbor | 0 | 1 | — | 0.0 |
| standalone-bypass | 0 | 1 | — | 0.0 |
| naive | 1 | 17 | 10 | 0.0 |
| strong-competent-baseline | 1 | 17 | 10 | 0.0 |
| strong-refined | 1 | 17 | 10 | 0.0 |
| classical-lk | 1 | 17 | 10 | 0.0 |
| centered-lk | 3 | 15 | 9 | 0.0 |
| oracle | 16 | 2 | 1 | 0.0 |

The oracle replay reproduced every numerical score. Nop raised the starter exception. The center-of-mass bypass failed the pyramid hash. Naive averages one head. The two symmetric optical-flow controls combine patch estimates and cycle correction. Strong-refined and classical-lk are archived winners. The fresh centered-lk control fits a local gain and intercept with a regularized 3D motion solve, two-head prior, smoothing and inverse correction. It passes both correspondence means but fails volume, cycle and bending means.

Reproduce controls with bash b-controls/run.sh independent/current/{standalone-bypass,naive,strong-competent-baseline,strong-refined,classical-lk,centered-lk,oracle} from the authoring directory. Raw logs and Harbor jobs are under b-controls/independent/current.

## SLA measurements

Headroom is 100 × (limit − oracle) / limit. Maxima are separate for each method.

| Axis | Oracle | Centered LK | Archived LK | Limit | Headroom |
|---|---:|---:|---:|---:|---:|
| rms mean | 0.0709878654662 | 0.100783228476 | 0.337737334665 | 0.135 | 47.42% |
| tail mean | 0.103057444752 | 0.156933252087 | 0.566088477738 | 0.208 | 50.45% |
| volume mean | 0.00842080764438 | 0.0282917417612 | 0.125357658419 | 0.0125 | 32.63% |
| cycle mean | 0.000606031223726 | 0.00220284683406 | 0.0151607487944 | 0.00134 | 54.77% |
| bend mean | 0.00293612387806 | 0.00670077173592 | 0.033884254189 | 0.00375 | 21.70% |
| rms max | 0.116612988604 | 0.208060294872 | 0.723762049162 | 0.198 | 41.10% |
| tail max | 0.210146787257 | 0.352846178029 | 1.10444858835 | 0.268 | 21.59% |
| volume max | 0.0171984619962 | 0.0614475734 | 0.255727422201 | 0.0265 | 35.10% |
| cycle max | 0.000783015984849 | 0.00342535089304 | 0.0299511990623 | 0.00172 | 54.48% |
| bend max | 0.00725744882407 | 0.0119149144249 | 0.0510930890117 | 0.0047 | -54.41% |
| CUDA bytes | 1010827264 | — | — | 2147483648 | 52.93% |
| Combined bytes | 2635440128 | — | — | 3221225472 | 18.19% |

ORACLE_FAILED: native Harbor reward 0.0, 16/18 passed. Brain-bias pairs 8 and 9 (zero-based) have bending 0.0072574488240671675 and 0.00684517686067876 mm^-1 versus 0.00470 maximum. Reproduced in fresh Docker. For 15% headroom each must be at most 0.003995.
