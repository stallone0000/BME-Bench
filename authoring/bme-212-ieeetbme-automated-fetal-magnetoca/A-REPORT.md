# Role A verification

## Scope and execution

The seed passed the strong-fit gate. The offline CPU task estimates fetal and maternal locations and absolute three-axis magnetic moments in the physical array frame. It extends the paper's synthetic validation to the moving-source model of Supplement 5. The trial generator makes non-planar vector loops with varying PQRST deflections, beat dilation, amplitude and rotation, respiration, drift, channel faults and structured empty-device noise. Each record has twelve one-second blocks at 250 Hz. All 480 cases per suite are independently instantiated. Rates can cross. No patient files, pretrained models, training, accelerator or network are needed. These tests measure performance on defined synthetic distributions and do not validate clinical use.

The fixed driver creates the trimmed upstream InverseSolver with the original ForwardModel and get_whitening_matrix. It calls the submitted solve, evaluates the segmented masked lead field and passes that operator, state and positions to recover. The trusted evaluator separately executes the full-aperture upstream forward_linear on submitted locations to score projections of submitted fetal moments on blind axes. It uses an independent NumPy implementation for truth. The staged worker receives only array inputs through pipes. The driver checks shape and float64 finiteness and the parent enforces source boxes, moment caps and all score ceilings. Only the two core edits are consumed. The parent checks the preserved prefix and immutable modules against digests. This interface check shares the container with the submission and provides no hostile-code sandbox guarantee.

On separate physics probes, maximum absolute discrepancies were 6.11e−16 for masked leads, 2.14e−14 pT for direct temporal fields, 5.23e−12 nA m² for inversion of clean fields and 6.18e−16 for truth scores. A 10% gain change produced 10% relative waveform, increment and field errors. Source exchange failed the fetal metric. See physics.py and physics.log.

The reference uses projected six-variable block Jacobians, temporal penalties, covariance weighting and conditional residual rejection. It then infers a continuous-phase fetal vector template, refits beat-specific timing, dilation and amplitudes under uncertainty and estimates maternal moments by local multiband shrinkage. The operator and regularized inverse implement the core physics. This CPU adaptation replaces the original optimizer and tests crosstalk directly at maternal events. It does not require the paper’s particular correlation penalty. The public Gaussian wave family makes the temporal model explicit without giving fitting instructions.

## Reproducibility

Harbor 0.28.0 parsed the task. Trials used the specified ARM64 dev tag built from environment and direct network-disabled Docker runs with two CPUs, all four thread variables set to 2 and a 3 GiB memory and swap ceiling. The small reference matrix kernels limit internal thread pools to one. The start time includes applying each patch and the verifier. Peak comes from cgroup memory.peak. The smoke check on the original image reported an incomplete inverse, then returned both expected shapes after the patch.

Rebuild the requested dev image, then use `./check.sh nop standalone_bypass decoupled_or_static strong_competent_baseline devA devB freshA freshB` in this directory. Per-run logs preserve unrounded arrays. Seed 40913 is the task suite. During calibration a pilot at 79562017 motivated tightening the worst field and event limits. After the limits were frozen, seed 26384119 independently redrew geometry, loops, motion, noise and faults for every profile. Only the seed differs in fresh.py. Both repeat pairs matched exactly at the regime, pooled and maximum levels.

| Run | Elapsed s | Peak MiB | Reward |
|---|---:|---:|---:|
| devA | 45.392 | 687.21 | 1.0 |
| devB | 51.867 | 689.00 | 1.0 |
| freshA | 53.317 | 690.01 | 1.0 |
| freshB | 55.372 | 689.93 | 1.0 |
| nop | 6.253 | 621.98 | 0.0 |
| standalone_bypass | 6.087 | 621.64 | 0.0 |
| decoupled_or_static | 64.108 | 672.84 | 0.0 |
| strong_competent_baseline | 94.302 | 691.67 | 0.0 |

The 600 s verifier allowance is 10.84 times the longest oracle trial. All four clean trials passed the fixed interface, source and physical checks on 480/480 records, with 6/6 pooled and 72/72 regime inequalities. Discrete gates have zero allowed violations. Runtime and memory are resource guards, outside the six error axes.

## Calibration

Each headroom is 100 × (ceiling − measured) / ceiling. Worst uses the largest regime mean for each metric. Relative errors use fractions.

| Lock | Metric | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pool | Position mm | 0.879 | 0.70814999 | 19.44% | 0.71037692 | 19.18% |
| pool | Fetal vector | 0.0546 | 0.04407000 | 19.29% | 0.04442433 | 18.64% |
| pool | Maternal vector | 0.0263 | 0.02116981 | 19.51% | 0.02139276 | 18.66% |
| pool | Missing field | 0.047 | 0.03782913 | 19.51% | 0.03842644 | 18.24% |
| pool | Maternal events | 0.0468 | 0.03771903 | 19.40% | 0.03710456 | 20.72% |
| pool | Fetal increments | 0.0756 | 0.06106013 | 19.23% | 0.06103136 | 19.27% |
| worst | Position mm | 1.12 | 0.90068268 | 19.58% | 0.87256418 | 22.09% |
| worst | Fetal vector | 0.0635 | 0.05118118 | 19.40% | 0.05191665 | 18.24% |
| worst | Maternal vector | 0.0375 | 0.03025506 | 19.32% | 0.02961759 | 21.02% |
| worst | Missing field | 0.055 | 0.04556547 | 17.15% | 0.04487169 | 18.42% |
| worst | Maternal events | 0.0549 | 0.04599165 | 16.23% | 0.04457716 | 18.80% |
| worst | Fetal increments | 0.0836 | 0.06729066 | 19.51% | 0.06945067 | 16.93% |

## Controls

The untouched workspace and the external nominal-geometry GLS reconstruction both leave the required inverse unimplemented. The external module is ignored by the driver. Both runs reached the original solve exception. The static control optimized a single six-coordinate pair by whitened variable projection over the record, then inverted and filtered the moments. The strong control uses the same robust, moving two-source localization as the reference, including iterative channel rejection and smoothness. It propagates noise covariance into four-band time-varying Wiener estimates with separate adult and fetal bandwidths. This is a full physical solution. Both numerical controls satisfied the format and physical checks. The temporal fidelity requirement separates the strong control from the reference.

| Control | Reward | Pooled failures | Regimes failing ≥2 axes |
|---|---:|---:|---:|
| nop | 0.0 | interface | — |
| standalone_bypass | 0.0 | interface | — |
| decoupled_or_static | 0.0 | 6/6 | 12/12 |
| strong_competent_baseline | 0.0 | 4/6 | 12/12 |

| Control or strong profile | mm | Fetal | Maternal | Missing | Event | Increment | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|
| decoupled_or_static pooled | 5.7927712 | 0.2603246 | 0.0828474 | 0.1983158 | 0.3246792 | 0.3308135 | Position mm, Fetal vector, Maternal vector, Missing field, Maternal events, Fetal increments |
| strong_competent_baseline pooled | 0.7081500 | 0.0737872 | 0.0211698 | 0.0661102 | 0.0676998 | 0.1038999 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 1 Moderate drift | 0.5521013 | 0.0646136 | 0.0188619 | 0.0584499 | 0.0577477 | 0.0959773 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 2 Deep fetal | 0.8558228 | 0.0906249 | 0.0211344 | 0.0808987 | 0.0839136 | 0.1187746 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 3 Fast lateral | 0.6073235 | 0.0640201 | 0.0217918 | 0.0587703 | 0.0607803 | 0.0956290 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 4 Crossed rates | 0.6317389 | 0.0754049 | 0.0163354 | 0.0680904 | 0.0695472 | 0.1046375 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 5 Weak moving | 0.7086758 | 0.0737516 | 0.0217607 | 0.0656357 | 0.0669198 | 0.1028326 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 6 Four missing channels | 0.6544589 | 0.0775215 | 0.0180440 | 0.0684329 | 0.0710898 | 0.1076489 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 7 Distant maternal | 0.9006827 | 0.0587710 | 0.0302551 | 0.0543760 | 0.0566986 | 0.0884245 | Maternal events, Fetal increments |
| 8 High floor and bursts | 0.7875367 | 0.0881724 | 0.0207822 | 0.0783221 | 0.0781306 | 0.1173245 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 9 Lateral channel loss | 0.7666123 | 0.0692696 | 0.0252812 | 0.0610574 | 0.0644238 | 0.0995991 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 10 Dominant maternal | 0.5078007 | 0.0708805 | 0.0150556 | 0.0638710 | 0.0665405 | 0.1028306 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 11 Strong correlated background | 0.7938691 | 0.0673074 | 0.0257546 | 0.0604269 | 0.0609249 | 0.0980869 | Fetal vector, Missing field, Maternal events, Fetal increments |
| 12 Slow fetal with faults | 0.7311772 | 0.0851090 | 0.0189809 | 0.0749914 | 0.0756801 | 0.1150335 | Fetal vector, Missing field, Maternal events, Fetal increments |

The development comparison initially found multiband recovery competitive with simple averaging. The final joint waveform fit improved fetal morphology and preserved the strong maternal estimator. A blind frontier-agent trial remains for independent evaluation. Passing the mechanical controls alone does not establish an agent failure rate.
