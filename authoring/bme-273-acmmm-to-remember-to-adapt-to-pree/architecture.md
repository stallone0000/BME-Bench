# Round 0 engineering report

## Scope and fit

T08_BSWS, neuro-signal, ARM64 CPU. The seed suggested a GPU. The 30-channel optical head and its spectral gradients are small enough for two CPU cores. No GPU slot, CUDA allocation, external checkpoint, internet access or additional package installation is needed. The Docker build uses the requested base and development tag. The task is a physical simulation of optical readout calibration. It establishes no clinical performance on humans. PROVENANCE.md documents how the original adaptation loop was scaled and which parts of the publication were replaced.

## Execution path

Each of 12 regimes has 16 independent streams of 12 paired exposures. The generator superposes a phase-integrated rate trajectory with respiratory modulation and pulse harmonics, colored and common lighting variation, signed tracking perturbations, and heteroscedastic detector noise on 8 skin sites and 2 optical references. Every exposure spans 300 RGB frames at 30 Hz. A calibration and its subsequent blind measurement share a perfusion field, with perturbations to nuisance transfer. Disturbances can vanish from calibration and resume during readout. Recurrent camera changes challenge an estimator that stores only the last state. The profiles emphasize the following combinations in zero-based order.

| Index | Dominant stresses |
|---|---|
| 0 | Bright illumination, weak tracking, revisits |
| 1 | Strong burst motion and low illumination |
| 2 | High detector noise, narrow perfusion spread, sustained domains |
| 3 | Cadence overlap and heterogeneous perfusion |
| 4 | Frequent camera changes and bright illumination |
| 5 | Near-pulse motion bursts with geometry drift |
| 6 | Noisy sustained camera blocks with intermittent motion |
| 7 | Strong light and cadence overlap during transfer |
| 8 | Rapid shifts with read noise, bursts and pulse overlap |
| 9 | Large tracking and lighting changes, similar skin sensitivities |
| 10 | High transfer drift and pulse-adjacent bursts |
| 11 | Combined noise, lighting, motion, overlap and recurrence |

The worker executes the editable evidence and proposal code in utils/util.py and trainer.py. Only the current calibration and pre-update residual state cross into the worker. The verifier independently loads hash-checked fixed source after removing the two editable spans. The actual committed projection goes through RppgEstimatorTrainer.continue_tta. The CPU port of the original single-clip cal_psd_hr evaluates both the latent and predicted waveforms. Its batched counterpart propagates gradients during adaptation. The time/frequency confidence, reduced Fisher mask, augmented versus current gradient correction and teacher update all act before the blind score. No standalone prediction path is consumed. The worker boundary separates ordinary solution code from the scoring process. It is not an isolation guarantee against a malicious root process.

The oracle matches cameras using the residual noise fingerprint, keeps unexcited nuisance directions from earlier exposures, estimates a low-rank plus diagonal background, and derives a provisional pulse beam. Moving harmonic exclusions and current-weighted history refine the optical projection. Amplitude calibration accounts for noise and compensates the decayed student offset. The fixed gradient update still changes the effective head. More aggressive cancellation can attenuate the pulse, increase read noise or distort the heart-band spectrum. A narrow spectral peak alone cannot pass the component tests.

## Mechanical checks

The nop control retains both unimplemented entry points. The standalone control supplies an independent chrominance pulse extractor and peak-rate estimator without wiring either hook. The static control uses a loaded minimum-variance beam with a nominal pulse steering vector. The strong control uses camera fingerprint retrieval, accumulated spectral covariances, subspace loading, a generalized eigensolver, candidate ranking by energy and physiological alignment, a fallback distortionless beam, power debiasing and student offset compensation. These controls are private under a-controls/.

All runs use the run wrapper with network disabled, automatic removal, the four requested thread environment settings, two cores and a 3 GiB cgroup limit. The installed Harbor configuration parser accepted task.toml. The public smoke test exercises a single input twice. The private audit verifies the ten literal thresholds against the contract. This gate measures oracle and control performance in Docker. No frontier agent was evaluated.

A preliminary stress run (seed 5514223596233433362) passed but returned 14.90% pooled gain and 13.69% worst motion margins. It became calibration data. A second pilot (6891560186591104141) cleared all pooled margins, with 26.11% worst gain and 14.63% worst illumination margins. Two worst-regime limits were recalibrated. A third eight-stream pilot (3843537113028994732) gave just 4.17% worst gain margin. To reduce the sampling variability of the small eight-stream test, we doubled the number of independent streams per regime, combining the original development draw and the third pilot. We recalibrated limits before drawing a completely independent 16-stream suite. All pilot runs passed the binary gate. Pilot measurements used for calibration do not count as final validation. The solver stayed fixed.

The first 16-stream holdout (7629141516453507069, 1284576210257870564) passed twice with 17.10–22.83% pooled margins. Worst-regime gain had a 32.59% margin. Worst noise and spectrum had margins of 14.92% and 14.50%. This led to a final revision of the regime ceilings. The per-regime gain budget now includes a read-noise term. For white noise with standard deviation σ and a unit-RMS pulse, the amplitude projection has nominal standard error σ/√300. The regime score budgets absolute gain bias plus twice this error, using measured detector noise. The pooled absolute gain and hard per-pair gain limits remain in force. This guard couples amplitude transfer and read noise on each camera family. The nominal allowance is an engineering convention, independent of any Gaussian confidence claim.

Development seeds are 734341 and 3843537113028994732. The final holdout seeds are 6042170499387138514 and 3045321662194749505. Each seed provides eight streams per regime. The holdout was drawn after the final scoring revision. Only the seed pair differs between the two verifiers. The holdout resamples camera geometries, pulse trajectories, noise levels and artifacts. The input family and the metric definitions are identical across these final runs.
