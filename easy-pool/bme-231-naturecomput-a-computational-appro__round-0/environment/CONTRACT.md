# Regional calibration and perturbation replay

## Execution

The grader imports `column` and `network` in a fresh Python 3 process. It calls `theta = column.identify(batch)` followed by `out = network.replay(batch, theta)`. Each function must call `column.advance` during its computation. In column.py preserve the bytes from the beginning through the last statement of advance. Replace the stub and add helpers below the fixed section. In network.py you may change any code. Each file must be a regular Python source file of at most 524288 bytes. Only these two files are copied. The input dictionary and arrays including theta are read-only. Return plain finite float64 NumPy arrays and keep stdout empty. Diagnostics may go to stderr.

Use deterministic offline computation with installed packages, two CPU threads and under 3 GiB total memory including grading. The worker has 540 seconds inside a 600 second verifier. It runs unprivileged with no project dependencies beyond the two files. No external files, subprocesses, network access or access to grader internals. The interface smoke check uses smaller dimensions.

## Axes and units

A graded batch has B = 216 independent virtual subjects in 12 equally sized conditions. Each has N = 68 regions in the same order across all arrays, R = 3 separate calibration sweeps per region, M = 20 recording frames per sweep, K = 6 spatial modes and L = 120 replay steps. Axis order below is literal, with zero-based indices. Arrays are float64 except integer lag. Each state is ordered (excitatory rate E in Hz, inhibitory rate I in Hz, excitatory adaptation W in pA). Each parameter vector is ordered (excitatory decay in ms, inhibitory decay in ms, adaptation increment in pA per spike, tonic input in Hz).

| batch key | shape | meaning |
|---|---|---|
| mean, spread | B,4 each | parameter centre and positive half-range |
| basis | B,N,K | supplied spatial loadings with unit row norms |
| nugget | scalar array | regional residual standard deviation fraction in (0,1) |
| initial | B,N,R,3 | calibration state at time zero |
| drive | B,N,R,2M | known additional input in Hz |
| sensor, color | B,N,R,2,2 each | nonsingular readout and noise matrices |
| drift | B | positive baseline variability multiplier |
| obs | B,N,R,M,2 | detector measurements with missing pairs |
| start | B,N,3 | shared replay state at time zero |
| weight | B,N,N | dimensionless tract weights, target then source |
| lag | B,N,N | positive integer tract delays in steps, target then source |
| sham, probe | B,N,L each | arm-specific additional input in Hz |

## Regional fields and calibration

Return theta of shape (B,N,4). Every value must lie within the corresponding closed mean ± spread interval, allowing 1e-12 absolute rounding. The same regional parameters apply across all sweeps and both replay arms. For each subject and each parameter separately, the latent spatial vector z is zero-mean Gaussian with covariance `(1-q²) basis basisᵀ + q² I`, where q is nugget. Draws are independent across subjects and parameters. The true parameter at a region is `mean + spread * tanh(0.7 z)` componentwise. The centre is a population property. The spatial average of an individual can differ.

The supplied advance function defines the exact discrete physics in both protocols. Its arguments are a triple of state components, a quadruple of parameter components and additional input in Hz. It returns the three components simultaneously after 2.5 ms. It handles tonic input, rectification, local recurrence, spontaneous activity and unit conversions internally. Step k uses the state at 2.5 k ms and the additional input indexed k, held for that step. There is no interpolation, warm-up or process noise beyond the supplied drives.

Calibration regions have no tracts. Each sweep begins afresh at initial. Frame m records the state at 5(m+1) ms, immediately after step 2m+1, without averaging. The clean detector vector is sensor times the column vector (ln(1+E), ln(1+I)). Matrix rows correspond to output channels. Additive error in detector coordinates is color times a two-vector whose component at frame m is

`intercept + slope * (2m/(M-1) - 1) + innovation`.

For each subject, region, sweep and component the intercept and slope are independent centred Gaussian draws with standard deviations 1.6 drift and 0.95 drift respectively. They are constant over that sweep. Each innovation independently has distribution N(0,1) with probability 0.945 and N(0,100) otherwise, with the second argument denoting variance. All draws are independent of the biological fields and supplied acquisition settings. Both readings are NaN on missing frames. Isolated gaps and blocks of missing frames carry no information about the hidden signal. Their frame indices and elapsed times remain unchanged. No clipping, rounding, padding or detector delay applies.

## Connected protocol

Return out of shape (B,N,2,L,3) with arms ordered sham then probe. Both start at start and have separate histories. Output index k holds the state **after** step k. No time-zero sample is returned. For the step beginning at tick k, each tract contributes its weight times the source E in that arm at tick k minus the tract lag. Tick zero and all earlier ticks have the start state. The additional input to advance is the supplied arm input at k plus all incoming contributions. Weights already include coupling gain, are nonnegative and have zero diagonal. All lags are final, with no distance conversion or other rounding. There is no long-range I or W input. Do not add stimulation or fluctuations beyond what is in the two arms.

All three output components must be nonnegative. With your returned theta the grader independently reconstructs both trajectories. Every component must agree to absolute error at most `2e-7 + 2e-7 * abs(reconstructed)` in its public unit.

## Binary score

All interfaces, limits and consistency tests above must pass. Six losses must each meet both inclusive upper bounds below. For each condition average over all subjects and regions in that condition and all additional axes specified. The pooled statistic is the unweighted mean of the twelve condition losses. No rounding, selection, ties or discarded cases enter the comparisons.

| Loss | pooled | each condition |
|---|---:|---:|
| Excitatory decay | 0.103 | 0.128 |
| Inhibitory decay | 0.077 | 0.091 |
| Adaptation increment | 0.129 | 0.162 |
| Tonic input | 0.0845 | 0.0985 |
| Population rates | 1.18 | 1.406 |
| Evoked response | 0.833 | 1.30 |

Each of the first four losses is mean absolute parameter error divided elementwise by the corresponding spread before averaging. For the final two let d be ln(1 + submitted rate) minus ln(1 + true rate), with truth simulated using the hidden regional fields. Population loss averages `asinh(abs(d)/0.02)` over both arms, all steps and both rate channels. Evoked loss averages `asinh(abs(d_probe - d_sham)/0.001)` over step indices 12 through L-1 inclusive and both rate channels, matching the same subject, region, step and channel across arms. W is checked for physical consistency only. The two scales preserve sensitivity to small propagated responses while compressing large transient errors. Reward is 1.0 if every check passes and 0.0 otherwise.
