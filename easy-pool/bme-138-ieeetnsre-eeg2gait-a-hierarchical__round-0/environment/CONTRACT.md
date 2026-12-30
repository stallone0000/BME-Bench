# Walking replay contract

## Submission and execution

Replace the lines between the existing `# BEGIN EDIT` and `# END EDIT` markers in each module. Preserve the markers and all text outside them, including indentation. Indent every nonblank line inside by at least eight spaces. Nested helpers and local imports are allowed. Only these two Python modules are copied into fresh working directories. Only the named methods are called. The verifier uses a separate, fixed copy of the graph and scoring code.

Use deterministic CPU computation, two CPU cores and at most 3 GiB total memory. The verifier has 600 seconds for the whole suite, including loading and scoring. No network, files for communication, process introspection, access to test material, changes to the fixed modules at runtime, or state carried between calls. Treat inputs as read-only. The two stages run in separate processes. A single process can serve multiple independent bouts. Use only the inputs of the current call. Do not encode side information in outputs.

An episode is a single continuous session-specific walking bout. All arrays except the graph object are NumPy float64. Every returned array must be a plain finite float64 ndarray of exactly the requested shape. Indices are zero based. Time is axis 0 in sampled arrays. For a graded bout N = 1100 and row i is at i/100 seconds, starting at zero. The first and last rows are both scored. All clocks are synchronized, with no delays, warm-up, resampling, phase registration or fitted offsets in scoring. Both stages may use the entire current bout, including later rows. There is no continuity between bouts or between the end and start of one bout. The smoke input is short and checks only the interface.

## Acquisition and calibration

`SensorGraph.restore(eeg, xyz, lead, gradient, nuisance, sigma)` returns the tuple `(z, d)`.

| Array | Shape | Meaning |
|---|---|---|
| eeg | N × 59 | Observed sensor potentials in µV. NaN means absent, never a measured zero. |
| xyz | 59 × 3 | Nominal electrode locations in mm relative to head centre. Axes point right, anterior, superior. |
| lead | 59 × 12 | Session calibration, µV per dimensionless source unit, nominal common-average reference. |
| gradient | 2 × 59 × 12 | Change in that calibration per mm toward the right and anterior respectively. |
| nuisance | 59 × 8 | Dimensionless sensor maps for additive background and contamination, including reference offset. |
| sigma | 59 | Positive sensor noise standard deviations in µV. |
| z | N × 12 | Estimated clean motor coefficients in the nominal source basis. |
| d | N × 2 | Estimated cap translation in mm, right then anterior, relative to the calibration position. |

The same electrode order applies everywhere. For row i the noise-free gait signal at the displaced sensors is the product of the matrix `lead + d[i,0]*gradient[0] + d[i,1]*gradient[1]` with the 12-vector `z[i]`. This first-order model is exact for the phantom, even during motion. The nominal target field is `z @ lead.T`. The reference always covers all 59 sites, including any missing channels. The nuisance contribution is the product of `nuisance` with eight unknown, time-varying amplitudes in µV. It is added after the displacement effect. Background includes oscillatory activity, ocular and motion components, and can correlate with walking. Independent zero-mean Gaussian sensor noise has the supplied standard deviations. Unmarked additive contact transients may persist across frames. Wireless gaps can remove groups of electrodes and make individual frames underdetermined. All nominal channels and both displacement coordinates remain targets throughout.

## Motor coordinates

The phantom has separate left and right stride phases in radians and positive, dimensionless excursion factors. There is no fixed starting phase. Phase increases with time, one turn per stride. The legs are approximately half a cycle apart, with varying asymmetry. Neither equal excursion nor exact phase opposition is guaranteed. The left and right blocks of z have six columns each. Within one block the true coefficients are the side's excursion times the ordered basis
`[cos φ, sin φ, cos 2φ, sin 2φ, cos 3φ, sin 3φ]`
at that row and side. Angles differing by full turns are equivalent. Phase zero is the positive first cosine axis, independent of any particular anatomical event.

For scale, stride rates are within 0.5–1.7 cycles/s, the interleg phase difference stays within 0.5 rad of opposition modulo a turn, and excursion is between 0.5 and 1.35. Excursion, relative phase, cadence and cap translation vary smoothly within a bout. Their modulations are predominantly below 1 Hz with occasional faster transitions. No absolute position, excursion or velocity is prescribed at either boundary.

## Fixed signal path and output

The grader passes the restored nominal field through `SensorGraph(xyz, lead).encode(z @ lead.T)` once per bout. The supplied code defines the exact calibration and arithmetic. The temporal filter sees four zero samples to the left and five to the right, with tap 4 aligned to the current sample. The graph uses Euclidean 3D separation strictly below 30 mm for distinct sites. It runs on the full nominal sensor set in evaluation mode. It preserves the time grid. Input to the network is cast to float32 and tokens are returned as float64.

`Trajectory.decode(tokens, graph, lead, atlas)` returns `a` with shape N × 6. Tokens have shape N × 12 and are the graph outputs, with no additional noise. The supplied graph is an equivalent fixed instance with the same calibration. Its `encode` accepts a time-by-59 nominal field. The lead array is the original nominal matrix. No displacement, raw signals or stage-one output arrays are available to this method.

The ordered outputs are left hip, knee, ankle, then right hip, knee, ankle. Use signed degrees relative to neutral, positive for flexion or ankle dorsiflexion. There is no wrapping. The session-specific `atlas` has shape 2 × 9 × 3 in degrees. Side order is left then right, joint order hip, knee, ankle. Row 0 gives the neutral-cycle mean. Rows 1 through 8 are coefficients in paired cosine then sine order for harmonics 1 through 4 of that side's stride phase. The target is the mean plus that side's excursion times the sum of the eight harmonic contributions. The mean itself does not scale. Ground truth uses the same latent phase and excursion as the clean EEG at that instant.

## Scoring

The hidden suite has 12 regimes of four independent bouts each. Within each bout, let D be the true translation, X the clean nominal field, Y the target angles and E = a − Y. Every mean and RMS below is over all entries of the indicated array, with RMS defined as the square root of the mean squared value. All calculations use float64 except the supplied graph and the last metric.

| Error, smaller is better | Bout value | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Displacement (mm) | RMS(d − D) | 0.400 | 0.507 |
| Motor field (µV) | RMS(z @ lead.T − X) | 0.0785 | 0.100 |
| Angle (°) | mean absolute value of E | 0.298 | 0.370 |
| Angular velocity (°/s) | RMS of predicted minus target velocities | 5.34 | 6.65 |
| Combined waveform error | L(a,Y) − L(Y,Y) | 3.57 | 4.25 |

Velocity for either array is 100 times the forward row difference, giving N−1 rows with no wrap or padding. The last metric uses `Trajectory()` with its fixed defaults. L(P,Q) is its scalar forward result on float32 tensors P.T and Q.T in degrees. Explicitly, let m be mean squared error and f be mean complex modulus of the difference of their unnormalized full discrete Fourier transforms along time. Use all N bins including DC, no detrending, taper, padding or one-sided scaling. With natural logarithm and g(x) = x + 0.1 log(1 − exp(−x) + 0.00001), L = (g(m) + g(f))/2. The subtraction also uses float32.

Average the four bout values for each regime, then average the 12 regime values with equal weight. Both columns of ceilings apply independently on all five axes. In addition every single sample must satisfy the following simulator bounds in absolute value, component by component.

| Quantity | Maximum |
|---|---:|
| Motor coefficient | 1.6 |
| Displacement | 5 mm |
| Angle | 95° |
| Angular velocity | 700°/s |

All limits are inclusive with no rounding or bonus for outperforming another axis. There is no event selection, tie-breaking, fitted alignment or excluded interval. Reward is 1.0 only on successful execution with valid outputs, all bounds satisfied and all ceilings met. Any failure gives 0.0.
