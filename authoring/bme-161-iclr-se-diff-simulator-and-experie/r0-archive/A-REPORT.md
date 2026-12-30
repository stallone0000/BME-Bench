# Role A verification report

## Scope and ground truth

The selected subsystem is the physiological calibration and decoder supervision path. The original release assumes a populated prior file and trained networks. Here a deterministic 500 Hz oscillator and explicit voltage evolution supply research phantoms. Every subject has ten paced calibration beats, twelve ECG lead traces (six frontal and six chest leads), and four distinct query beats. Each suite has 288 independent subjects, 2,880 calibration windows and 1,152 held-out beats. There is no clinical database or model training dependency. CPU-only execution avoids a GPU reservation.

The starter retains the upstream residual blocks, MiniDecoderMSE, clean-latent calculation and frontal derivative kernel. The oracle installs the fitter and replaces the defective beat loss. The verifier imports the actual edited modules in a child process, observes the frozen decoder's forward call, and obtains the three objective values and full gradients through the decoder to a 4 × 4 × 128 noise tensor. In a separate process with fixed kernel digests it independently recomputes those tensors and gradients, then measures how the submitted guidance differs from guidance using the hidden physical parameters. An unrelated executable cannot feed this interface. No name matching or source keyword gate is used.

The substrate was checked against commit dd0a476d490a1ae3dbfd346e9ce57820014ff907. Extracting lines 1–3, 6, 77–105 and 288–347 of vae/vae_model.py and removing trailing blanks reproduces the shipped decoder byte for byte. The prefetch is unchanged.

All twelve channels contribute to estimation of eight independent source vectors. Rapid phase shifts and amplitude restitution interact with the changing clock, missing traces, lead-specific trends, offset steps and colored noise. The oracle jointly fits 80 gain coefficients, 15 morphology terms and eight independent trigger corrections. It projects out drift in differenced traces and uses a linearized constrained solve with analytic derivatives. The last iterations account for groups of contaminated increments, reducing the influence of sustained bursts on weak deflections. A pilot with only pointwise weights gave 12.93% worst atrial headroom. The revised fit improved this margin without increasing the atrial ceiling. The spectral check compares corresponding held-out spectra. The training loss instead uses all pairs to match ensemble statistics.

## Reproduction and evidence

From this private folder, run `./verify.sh build` and `./verify.sh dev1 dev2 fresh1 fresh2 blind1 blind2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The Docker runs use the authorized tag, no network, two CPUs, no GPU, a 3 GiB memory and swap limit, and automatic container removal. A separate bind mount substitutes only the seed for the independent suite. The trial logs are in runs/. The unfinished GPU draft was preserved privately in previous-draft/. Its observed container memory exceeded the requested 3 GiB ceiling. No draft weights or hidden inputs enter this build. The final manifest uses the requested CPU-only option. Tests ran directly through Docker, without an end-to-end Harbor agent trial.

The independent cases were first run after freezing the revised reference. Their worst guidance headroom was 24.04%, so the ceiling was tightened from 2.10 to 2.06 percent without changing either solver. All controls and both suites were rerun. A third stream (blind, seed 93102847) was generated only after that last threshold change and run twice with no further fitting.

The development stream starts from 218493 and the independent stream from 619043872, with separate per-regime and per-subject random generators. The simulator and metrics are unchanged across streams. Both runs of each stream produced identical unrounded scores in all 72 regime cells. A separate audit in audit_phantom.py checks capture bounds and recomputes every query using an explicit scalar-step recurrence and independent limb arithmetic. The maximum permitted absolute discrepancy in that audit is 1e−12 mV. All 864 subjects passed. Peak absolute ground truth voltages were 2.094, 2.117 and 2.176 mV, respectively, in development, independent and blind streams.

| Run | Reward | Complete verifier (s) | Peak cgroup MiB | 600 s budget / runtime |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 39.440 | 745.82 | 15.21× |
| dev2 | 1.0 | 38.017 | 745.56 | 15.78× |
| fresh1 | 1.0 | 38.222 | 744.08 | 15.70× |
| fresh2 | 1.0 | 41.479 | 746.38 | 14.47× |
| nop | 0.0 | 3.415 | 687.37 | 175.68× |
| standalone_bypass | 0.0 | 3.205 | 687.25 | 187.18× |
| decoupled_or_static | 0.0 | 17.461 | 708.41 | 34.36× |
| strong_competent_baseline | 0.0 | 58.717 | 762.08 | 10.22× |
| blind1 | 1.0 | 48.477 | 746.59 | 12.38× |
| blind2 | 1.0 | 31.201 | 744.89 | 19.23× |

## Continuous locks

Headroom is 100 × (1 − error / limit). Worst means the maximum over the twelve regime means for that axis. The gate is inclusive and uses full precision. Voltages are in µV, slew in mV/s, spectrum in natural log units and guidance in percent.

| Axis | Lock | Limit | Dev | Dev margin | Independent | Independent margin |
|---|---|---:|---:|---:|---:|---:|
| voltage | pool | 7.2 | 5.786052 | 19.64% | 5.8131 | 19.26% |
| voltage | worst | 8.7 | 7.073907 | 18.69% | 6.988877 | 19.67% |
| slew | pool | 0.247 | 0.1977305 | 19.95% | 0.1968544 | 20.30% |
| slew | worst | 0.294 | 0.23482 | 20.13% | 0.2254336 | 23.32% |
| atrial | pool | 6.6 | 5.339662 | 19.10% | 5.274764 | 20.08% |
| atrial | worst | 8.0 | 6.746113 | 15.67% | 6.660203 | 16.75% |
| late | pool | 7.35 | 5.93226 | 19.29% | 5.981209 | 18.62% |
| late | worst | 9.18 | 7.368708 | 19.73% | 7.208442 | 21.48% |
| spectral | pool | 0.0545 | 0.04371149 | 19.80% | 0.04331149 | 20.53% |
| spectral | worst | 0.0648 | 0.05156519 | 20.42% | 0.05282217 | 18.48% |
| guidance | pool | 1.8 | 1.438569 | 20.08% | 1.403642 | 22.02% |
| guidance | worst | 2.06 | 1.682113 | 18.34% | 1.595187 | 22.56% |

### Additional blind replication

Both runs matched on every regime mean. The limits are unchanged.

| Axis | Pooled | Pooled margin | Worst regime | Worst margin |
|---|---:|---:|---:|---:|
| voltage | 5.751655 | 20.12% | 6.919291 | 20.47% |
| slew | 0.1956871 | 20.77% | 0.2394903 | 18.54% |
| atrial | 5.343286 | 19.04% | 6.782101 | 15.22% |
| late | 5.792666 | 21.19% | 7.05281 | 23.17% |
| spectral | 0.04389683 | 19.46% | 0.05210537 | 19.59% |
| guidance | 1.432801 | 20.40% | 1.672141 | 18.83% |

## Invariants

| Hard lock | Dev per run | Independent per run | Allowance |
|---|---:|---:|---|
| Finite fit, schema, physical parameter bounds, all challenge orderings | 288/288 | 288/288 | zero violations |
| Held-out voltage envelope and projected leads | 1152/1152 | 1152/1152 | zero violations |
| Actual decoder calls on submitted loss path | 288/288 | 288/288 | zero omissions |
| Loss values and complete gradient tensors | 864/864 | 864/864 | zero out-of-tolerance values |
| Every regime and pooled lock | 78/78 | 78/78 | zero failures |

The blind stream passed the same invariant counts as the independent stream. The frontal identities are guaranteed by the rendering basis. Scalar and gradient tolerances are 2e−8 absolute plus 2e−7 relative. Categorical gates have no percentage slack. Elapsed time is recorded for resource validation and is not a performance score.

## Negative controls

The untouched starter passes smoke. The separate executable successfully emits parameters for its local input. Both fail all three reference losses on the first production probe. The standalone control runs a complete alternate fitter, leaving production modules unchanged. The static control uses affine detrending, variance-weighted least squares, and frontal projection. The strong control has the same fully differentiable training implementation as the oracle. It fits the full nonlinear morphology, stress responses and trigger corrections with a joint lead-constrained solve, exact AR(1) innovation filtering, per-trace affine nuisance elimination and fourteen iteratively reweighted Huber iterations. It passes every functional gate. Persistent electrode shifts contaminate its innovations beyond the transition, biasing the broad deflections.

| Control | Voltage | Slew | Atrial | Late | Spectral | Guidance | Failed pooled axes | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 46.73647 | 3.717129 | 18.58691 | 33.98591 | 0.4686649 | 39.01843 | 6 | 12 |
| strong_competent_baseline | 8.814495 | 0.2537543 | 7.780148 | 9.832211 | 0.05707398 | 1.673861 | 5 | 4 |

### Strong control by regime

| Regime | Physical emphasis | Failed regime ceilings |
|---|---|---|
| 0 | Narrow complex with steps | late |
| 1 | Broad complex, inverted T | none |
| 2 | Early P and strong restitution | late |
| 3 | Delayed T and drift | none |
| 4 | Tall early T | none |
| 5 | Slow rate and inverted T | voltage, atrial, late |
| 6 | Faster pacing with motion | none |
| 7 | Very broad complex and reduced T | voltage, atrial, late |
| 8 | Low T, high colored noise | late |
| 9 | Frequent electrode steps | voltage, atrial, late, spectral |
| 10 | Delayed inverted T with motion | late |
| 11 | Narrow complex with heavy dropout | voltage, slew, atrial, late, spectral |

## Contract audit

The public contract defines the zero-based origin, all 299 forward transitions, wrap interval, zero voltage initialization, absence of inter-window history, timing nuisance constraints, exact projection, acquisition units and missingness. It specifies spectral bins, all-pairs versus matched comparisons, normalization, probe source, tensor ordering, exact tolerances and inclusive regime and pooled comparisons. There is no peak detection, sorting decision, tie break or causal streaming window. The only public example is the schema smoke. Difficulty evidence comes from the numerical controls. No frontier model trial was conducted.
