# Paced ECG calibration and training contract

## Execution

Only edit `utils/calibration.py` and `utils/simulator_trainer.py`. Both are imported from the workspace in isolated Python on CPU, with one numerical thread. Put any helpers in those files. No external files, persistent cross-subject state, network, process control, runtime patching, test access or side effects. Use deterministic calculations. No training or downloaded weights are needed. The full verifier has 600 seconds on two CPUs. Keep combined memory below 3 GiB. Only the supplied decoder is evaluated, with identical initial parameters for all subjects. The harness verifies the supplied engine, plant, frontal kernel, package initializers and decoder by digest. It calls the two production entry points once per subject. Treat all inputs as read-only.

## Calibration capture

`utils.calibration.fit(data)` receives a dict. Arrays are NumPy float64. The ten rows are an unordered challenge set for one subject. This is an offline fit with all rows available together. There is no continuity, history or padding across windows.

| Key | Shape | Meaning |
|---|---|---|
| y | 10 × 12 × 300 | recorded voltage in mV. An unavailable lead is all NaN for that row. Other traces are finite |
| phase | 10 × 300 | unwrapped instrument phase in radians, strictly increasing with phase zero at sample 100 |
| u | 10 | distinct dimensionless challenge settings in [−1,1], centered at zero, five negative and five positive |
| center, width | 5 each | nominal landmark phases and positive nominal angular widths, radians |
| sigma | 10 × 12 | positive stationary noise standard deviations, mV before motion contamination |
| rho | Python float | shared lag-one noise correlation, 0 < rho < 1 |

Lead order is I, II, III, aVR, aVL, aVF, V1 through V6. Landmark order is P, Q, R, S, T. All indices are zero-based. Each window has samples 0 through 299 at 500 Hz. Time in seconds relative to the pacing trigger is (index − 100)/500, so the right endpoint at +0.4 s is excluded. A trigger is a phase reference, with no requirement that a voltage extremum occurs there. Instantaneous rates are in [45,105] bpm. Each lead retains at least three traces of each sign of challenge.

Return a tuple `(c, d, w, A, B)` of finite NumPy float64 arrays. The first three have shape (5,), the last two (8,5). Independent source rows are I, II and V1 through V6. The authoritative clean instrument response is `utils.plant.render(eta, u, phase)`, where eta is this tuple. It accepts any batch length and returns (batch,12,300). The landmark centers are c + u d in radians, widths w in radians, and signed drive coefficients A + u B in mV/s per radian. All leads share the timing and widths. The fixed projection M makes III = II − I, aVR = −(I+II)/2, aVL = I − II/2 and aVF = II − I/2. Phase offsets wrap to [−π,π). Voltage starts at zero for every crop. The source at the left sample drives the following transition with a one-second voltage decay time constant. There are 299 transitions and no periodic join. The nominal vectors are approximate. Each true center differs from nominal by at most 0.4 nominal widths, |d| is at most 0.5 nominal widths and true widths are within 20% of nominal.

For calibration only, the clean capture is the instrument response at `phase - jitter[:,None]`. The unobserved trigger error in radians is shared across leads and landmarks within a beat. Its magnitude is at most 0.16, its sum is zero and its dot product with u is zero. Each observed trace also has its own additive offset and linear drift, stationary zero-mean Gaussian noise with covariance sigma² times rho raised to the absolute sample separation, and possibly one abrupt offset change persisting through the end of the crop. The change may start with a burst of extra white noise. Noise is independent across traces. There is no unknown gain, lead permutation or time interpolation. At prediction time four new clocks and challenges are supplied without trigger error, drift, motion or noise. They are never available to fit.

Every returned calibration must satisfy all of the following, inclusively, component by component.

* 0.035 ≤ w ≤ 0.50, |c| + |d| ≤ 2.95, |A| + |B| ≤ 6000.
* Adjacent centers stay ordered with gap ≥ 0.04 rad for all u in [−1,1].
* Absolute clean voltage on every query sample is ≤ 5 mV. The fixed projection is part of scoring. There is no independently submitted voltage array.

## Training interface

Keep the supplied `get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase)` entry point in `utils.simulator_trainer` and its clean-latent decoding path. The provided decoder must run on the actual input. Repair `beat_losses` in that module. The engine in `engine.py` fixes the schedule, deterministic initial decoder weights and probe distribution. These are numerical training probes, with no claim of trained signal quality. Inputs xt and noise_estim are double CPU tensors (4,4,128), t is a length-four vector of zero-based schedule indices. The decoder gives four beats, transposed by the entry point to h of shape (4,12,300). The remaining inputs are the fitted tuple and NumPy float64 query arrays u (4,) and phase (4,300), in matching order.

Return one CPU torch.float64 tensor of shape (3,) containing the following mean losses, in order. The mean is over all entries indicated, including batch. Preserve the graph to noise_estim for each loss. No gradient is requested for the fitted parameters.

1. **Dynamical residual**. D is 500 times the forward sample difference of h, without padding. F is `plant.drive(eta,u,phase)` minus the voltage at the left sample of each transition (unit decay rate). Score the mean squared difference of D and F over all twelve leads and 299 transitions.
2. **Frontal residual**. Compare D on the first six leads to the six parent combinations of F given by `utils/frontal.py`. In order they are II−III, I+III, II−I, −(I+II)/2, (I−III)/2, (II+III)/2, using the corresponding rows of F. Take the mean squared difference over those six leads and all transitions. The parent voltages are the decoded states even when the decoded leads violate the projection.
3. **Spectral residual**. S of a trace is the natural log of 0.05 plus the magnitude of its unnormalized 300-point real FFT after subtracting that trace's mean, i.e. log(0.05 + |FFT|). Use bins 1 through 24 inclusive, up to 40 Hz. No taper, padding or one-sided doubling. Average squared differences of S over all 16 pairs of decoded beat and clean fitted query beat, matching lead and bin, then over all leads and bins.

Each scalar and every component of its gradient with respect to noise_estim must be finite and within `2e-8 + 2e-7 * abs(reference)` of the independent calculation using the submitted calibration. No rounding or clipping.

## Binary evaluation

There are twelve hidden regimes of 24 subjects each. Each subject has a distinct morphology, capture and probe. Let H and T be the clean fitted and true responses on the same four query clocks and challenges. E = H − T. RMS is the square root of the unweighted mean of squares over all entries of the specified array. Subject errors use all four beats and all twelve leads. No shift, scale or baseline readjustment is applied.

| Error | Per-subject definition | Pooled limit | Each regime limit |
|---|---|---:|---:|
| Voltage (µV) | 1000 RMS(E) | 7.2 | 8.7 |
| Slew (mV/s) | 500 RMS(forward sample difference of E) | 0.247 | 0.294 |
| Atrial window (µV) | 1000 RMS(E on samples 0 through 64) | 6.6 | 8.0 |
| Late window (µV) | 1000 RMS(E on samples 150 through 299) | 7.35 | 9.18 |
| Spectral | RMS(S(H) − S(T)) over corresponding query beats | 0.0545 | 0.0648 |
| Guidance (%) | 100 ‖Gfit − Gtrue‖ / (‖Gzero − Gtrue‖ + 1e−12) | 1.8 | 2.06 |

For guidance, G is the gradient with respect to noise_estim of the first loss plus the second plus ten times the third. Gfit comes from the submitted training path. Gtrue uses the true parameters. Gzero uses a zero source and zero clean target, retaining the decoded voltage decay in F. All use the same latent and decoder probe. Norms are Euclidean over all entries.

Each regime score is the arithmetic mean of its subject errors, separately for each column of measurements. The pooled score is the arithmetic mean of the twelve regime scores. Reward is 1.0 only if all pooled and all regime scores are at or below their limits, every physical and training check passes and execution succeeds. Otherwise reward is 0.0. Comparisons use unrounded float64 values.
