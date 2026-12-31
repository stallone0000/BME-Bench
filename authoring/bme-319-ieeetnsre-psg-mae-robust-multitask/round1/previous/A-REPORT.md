# Role A verification

## Scope and critical path

Passed the fit gate. This is the signal reconstruction branch of the five-lead system. No clinical performance claim is made. The source map and version differences are in PROVENANCE.md. The reconstruction target is the clean signal underlying the observed regions of complementary masks. The two banks have different interference even on the same epoch. The inverse problem requires preserving clinically interesting transients amid pickup of similar spectral content.

The generator runs the upstream channel mask routine conditioned on both views seeing every channel at least twice. One shared encoder unfolds each 30 s input into ten patches. Its editable bottleneck emits five compressed coefficient streams. The parent process keeps clean labels and masks in memory, the prediction process receives observations, and the parent applies the two-axis upstream decoder patch by patch before remasking and fusion. The parent scores channel reconstruction with loss_recon_val and sim_loss and measures distortion of the upstream loss_cont per-negative hinges. The encoder prefix, decoder, mask, loss functions and package initializer have integrity checks. The worker has no standalone prediction interface. Only the editable encode path is changed by the solution. The projection smoke and solved smoke both returned Interface OK. A separate parity check in a-controls/parity.py verified complementary support, the mean of the exposed hinges against the upstream scalar reduction, and decoder order against direct patch synthesis.

The original neural blocks are present for experimentation but unnecessary for this inverse problem. The task replaces training with fixed decoder weights and a deterministic estimator. No proprietary corpus, checkpoint or GPU is needed. The reference uses channel-dependent spectral weighting and alternates a joint signed rank-one impulse-response fit in the individual noise metrics with a shared time-varying gain estimate. The latter uses whitened residuals, pooling across currently connected leads and a banded curvature-penalty solve across the epoch. The fitted pickup is removed before projection. Excessively flexible cancellation erases real muscle and cortical detail. Insufficient tracking leaves false flow energy during suppression and perturbs the time alignment loss.

An initial version with independent transfer paths was too easy. The full adaptive channelwise solver passed, with pooled errors 0.01051576, 0.05913952, 0.00340365, 0.09580879 and 0.08285177. The old run is retained under round0/. The final task models common-mode pickup through one bank response with signed lead gains, making shared system identification consequential. The oracle takes advantage of the common response. The earlier baseline was preserved unchanged and a second joint baseline added. A pilot with 96 epochs per regime had unstable worst contrast margins, so I increased coverage to 144. Local source comparisons confirmed that generate_masks, sim_loss, loss_recon_val and both decoder forward methods retain their upstream syntax trees apart from the standalone mask function decorator.

## Physical coverage

Each suite has 12 regimes of 144 independent epochs with fresh masks, paths, modulation, spectral content, event timing and monitor waveforms. The zero-based profiles in tests/phantom.py span waking with mild interference, light sleep with partial attenuation, spindle-rich sleep with suppressed flow and arousal, slow-wave sleep with colored noise, rapid eye activity with deep attenuation, narrowband pickup with low chin tone, slow sleep with fast modulation and suppressed flow, strong arousal with contact shift, waking with fast gain changes, light sleep with attenuated flow, high sensor noise with intermittent flow, and eye activity with partial attenuation. Epoch generation is independent within each regime. I calibrated on development seed 63190531 and pilot seeds 858301041 and 303819441. Both pilot draws passed with the smaller suite but had only 14.29% and 11.25% worst contrast headroom respectively at the limits then in effect. I increased sample size and allowed for this variation in setting the final contrast ceiling. After increasing to 144, a verification draw with seed 760401359 passed but had marginal worst headroom on chin (14.80%) and contrast (25.55%). It was folded into calibration and those two limits alone were adjusted to 0.00915 and 0.0424. The final holdout seed 912503819 was evaluated only after freezing the new contract. No final holdout tuning.

## Oracle results

Headroom is 100 × (limit − error) / limit. Worst means the largest of the 12 regime errors independently on each axis. Values shown to eight decimal places are for reporting only.

| Lock | Neural | Chin | Flow | Shape | Contrast |
|---|---:|---:|---:|---:|---:|
| pool limit | 0.00569000 | 0.00512000 | 0.00440000 | 0.02870000 | 0.03060000 |
| dev pool | 0.00465444 | 0.00424302 | 0.00360821 | 0.02365470 | 0.02487908 |
| dev pool headroom | 18.20% | 17.13% | 18.00% | 17.58% | 18.70% |
| fresh pool | 0.00455102 | 0.00423998 | 0.00359741 | 0.02325786 | 0.02466131 |
| fresh pool headroom | 20.02% | 17.19% | 18.24% | 18.96% | 19.41% |
| worst limit | 0.01012000 | 0.00915000 | 0.00813000 | 0.05000000 | 0.04240000 |
| dev worst | 0.00802619 | 0.00732317 | 0.00660466 | 0.03996060 | 0.03410462 |
| dev worst headroom | 20.69% | 19.97% | 18.76% | 20.08% | 19.56% |
| fresh worst | 0.00774422 | 0.00741260 | 0.00661359 | 0.03998352 | 0.03343185 |
| fresh worst headroom | 23.48% | 18.99% | 18.65% | 20.03% | 21.15% |

| Run | Reward | Flow inversions / pairs | Seconds in grader | Peak bytes | Timeout multiple |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 0 / 9753 | 49.024 | 1994764288 | 12.24× |
| dev2 | 1.0 | 0 / 9753 | 47.001 | 1996337152 | 12.77× |
| fresh1 | 1.0 | 0 / 9491 | 50.981 | 1990959104 | 11.77× |
| fresh2 | 1.0 | 0 / 9491 | 48.351 | 1995104256 | 12.41× |

All four runs passed the finite tensor, shape, type, immutable file and zero-inversion requirements. Those are exact gates without percentage slack. Repeated runs matched on all reported regime values, pooled values, maxima and inversion counts. Time is elapsed time in main including synthesis, worker startup, inference and scoring, excluding initial grader imports. Peak is cgroup memory.peak. No GPU was exposed.

## Controls

All five ran through the same test.sh on the development seed. Each log ends with the numeric reward read from the verifier file.

| Control | Neural | Chin | Flow | Shape | Contrast | Pooled misses | Regimes failing ≥2 axes | Flow reversals | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 2.63225719 | 2.64709893 | 2.64754205 | 4.43832638 | 2.83814738 | 5 | 12 | 1894 | 0.0 |
| standalone_bypass | 2.63225719 | 2.64709893 | 2.64754205 | 4.43832638 | 2.83814738 | 5 | 12 | 1894 | 0.0 |
| decoupled_or_static | 0.26156279 | 0.26353500 | 0.25525827 | 1.07899027 | 0.49295518 | 5 | 12 | 20 | 0.0 |
| joint_svd | 0.00572041 | 0.00518028 | 0.00449954 | 0.02928836 | 0.02912016 | 4 | 0 | 0 | 0.0 |
| strong_competent_baseline | 0.01051442 | 0.05866414 | 0.00340498 | 0.09543985 | 0.08249611 | 4 | 12 | 0 | 0.0 |

The untouched starter simply projects the contaminated patch. The bypass installs a separate lagged least-squares and Wiener filter without changing the shared model, so its scored output equals the starter. The static control estimates a full signed twelve-tap path from observed samples on each lead and bank using ridge regression. The joint_svd control uses those lags, the reference spectral weights, six iterations of gain estimation with the same banded smoother, and a common path estimated via confidence-weighted SVD of normalized channel ridge fits with re-estimated signed gains. The strong_competent_baseline control knows the correct tap support and uses the reference spectral priors. It alternates generalized ridge regression with a smooth nonstationary gain per channel for six iterations, solving regularized banded systems through gaps. It handles the actual codec, masks and all scoring requirements. Its channel-specific gains have less evidence when the observed lead has little usable bandwidth.

The adaptive channelwise solver violated at least three local ceilings in each of the twelve regimes. The extra joint SVD solver cleared the individual regime ceilings but failed four pooled axes. Its neural error in particular is close to the pooled cap. The results establish discrimination against the tested methods, not a guarantee against all possible agents.

| Strong control regime | Neural | Chin | Flow | Shape | Contrast | Misses |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.00687512 | 0.06818736 | 0.00274277 | 0.09118599 | 0.07149950 | 3 |
| 1 | 0.01320965 | 0.06141727 | 0.00497204 | 0.10652982 | 0.08155940 | 4 |
| 2 | 0.00971524 | 0.06434435 | 0.00275962 | 0.09849213 | 0.10094601 | 3 |
| 3 | 0.00783398 | 0.05182175 | 0.00197831 | 0.07796854 | 0.07071148 | 3 |
| 4 | 0.01155233 | 0.07775688 | 0.00384237 | 0.11770627 | 0.11281615 | 4 |
| 5 | 0.00919584 | 0.03705289 | 0.00191112 | 0.07014797 | 0.05590636 | 3 |
| 6 | 0.01138247 | 0.06461018 | 0.00492131 | 0.10678074 | 0.10905474 | 4 |
| 7 | 0.01251057 | 0.03961830 | 0.00285860 | 0.08650281 | 0.07018313 | 4 |
| 8 | 0.00972554 | 0.05814368 | 0.00381912 | 0.09132105 | 0.06131234 | 3 |
| 9 | 0.01019550 | 0.04819841 | 0.00195809 | 0.08506404 | 0.07925429 | 4 |
| 10 | 0.01326304 | 0.06432690 | 0.00630227 | 0.11164799 | 0.08558550 | 4 |
| 11 | 0.01071383 | 0.06849174 | 0.00279419 | 0.10193087 | 0.09112438 | 4 |

## Reproduction and audit

The private run helper builds the authorized development tag and runs CPU containers with removal, no network, a 3 GiB limit, two CPUs and all four thread variables set to 2. From this directory use ./run build, ./verify dev verified1, ./verify dev verified2, ./verify fresh blind1, ./verify fresh blind2, then ./verify with each control name. The fresh helper substitutes only the generator seed in a temporary grader. The repeat check and these tables are generated by report.py. The verified and blind oracle logs and named control logs preserve all per-regime scores.

The public contract specifies bank order, tensor rows, sample and patch indexing, lag signs, epoch edges, flow ties, masked reductions, distances, thresholds and offline access. It contains no solution procedure. Only a one-epoch schema smoke is included. The handoff manifest lists public hashes. The verification here is direct Docker execution, without an independent blind agent trial.
