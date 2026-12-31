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

## Dual limits and margins

Headroom is 100 × (limit − loss) / limit. Each worst value is the largest regime score on that axis. The regime gain score includes two nominal standard errors of detector noise. All other scores are means. All comparisons use full precision.

| Lock | Axis | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Gain | 0.015 | 0.0123054 | 17.96% | 0.0123594 | 17.60% |
| Pooled | Light | 0.093 | 0.0751665 | 19.18% | 0.0758697 | 18.42% |
| Pooled | Motion | 0.066 | 0.0532235 | 19.36% | 0.0533983 | 19.09% |
| Pooled | Noise | 0.305 | 0.2466379 | 19.14% | 0.2512937 | 17.61% |
| Pooled | Spectrum | 0.0355 | 0.0286378 | 19.33% | 0.0289988 | 18.31% |
| Worst | Gain | 0.073 | 0.0576107 | 21.08% | 0.0583636 | 20.05% |
| Worst | Light | 0.1195 | 0.0968888 | 18.92% | 0.0975678 | 18.35% |
| Worst | Motion | 0.0775 | 0.0619102 | 20.12% | 0.0632875 | 18.34% |
| Worst | Noise | 0.478 | 0.3702668 | 22.54% | 0.3835753 | 19.75% |
| Worst | Spectrum | 0.0515 | 0.0394013 | 23.49% | 0.0395315 | 23.24% |

## Oracle runs

| Suite | Reward | Nonzero residual updates / 2304 | Peak proposal norm (≤2) | Gain range (0.2–1.8) | Scoring loop s | Cgroup peak MiB |
|---|---|---:|---:|---|---:|---:|
| dev1 | 1.0 | 1650 | 0.79569 | 0.71832–1.09937 | 28.91 | 594.6 |
| dev2 | 1.0 | 1650 | 0.79569 | 0.71832–1.09937 | 25.18 | 594.7 |
| fresh1 | 1.0 | 1596 | 0.75054 | 0.77275–1.05496 | 31.87 | 594.2 |
| fresh2 | 1.0 | 1596 | 0.75054 | 0.77275–1.05496 | 26.31 | 594.6 |

Identical full precision results within each pair of runs, across all 60 regime cells and five pooled values. The scoring timer includes worker startup and excludes interpreter/import startup in the parent. The cgroup peak covers the whole container including the smoke check. All 2304 proposals and all committed heads passed format, finiteness and per-pair checks in each run.

Conservative full run durations in table order are [35, 31, 39, 33] seconds using the creation and last-write times of the new logs with one second for rounding. These include Docker startup, solution installation and smoke. The 600 s timeout is at least 15.4 times the slowest run.

## Controls

| Control | Reward | Pooled gain | Light | Motion | Noise | Spectrum | Regimes over a cap | Regimes over ≥2 caps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | No proposal | — | — | — | — | — | — |
| standalone_bypass | 0.0 | No proposal | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 0.3247007 | 1.1569384 | 0.5512615 | 0.3623708 | 0.4491447 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.0403887 | 0.1486819 | 0.1617597 | 0.2519638 | 0.0723963 | 11 | 6 |

Strong baseline per-regime scores. Bold values exceed a regime ceiling.

| Regime | Gain | Light | Motion | Noise | Spectrum |
|---|---:|---:|---:|---:|---:|
| 0 | 0.041115 | 0.117597 | **0.093760** | 0.221167 | 0.036011 |
| 1 | 0.051734 | 0.112706 | **0.121581** | 0.236121 | **0.053171** |
| 2 | **0.130711** | **0.271332** | **0.342881** | 0.366560 | **0.170408** |
| 3 | 0.054231 | 0.083911 | **0.079122** | 0.190110 | 0.027138 |
| 4 | **0.090823** | **0.159830** | **0.152964** | 0.257142 | **0.058080** |
| 5 | 0.056071 | 0.114877 | **0.115662** | 0.234635 | 0.050852 |
| 6 | 0.058901 | **0.138552** | **0.144053** | 0.275281 | **0.068360** |
| 7 | 0.061850 | 0.115711 | **0.092450** | 0.207634 | 0.037188 |
| 8 | **0.122272** | **0.267501** | **0.359506** | 0.330436 | **0.178348** |
| 9 | 0.040529 | 0.104382 | **0.094713** | 0.224372 | 0.032577 |
| 10 | 0.037473 | 0.106470 | 0.077227 | 0.192453 | 0.033679 |
| 11 | **0.088085** | **0.191313** | **0.267198** | 0.287654 | **0.122943** |

Run logs under measured/ contain unrounded scores, invariants and resource readings. Rebuild and repeat with ./gate from this private directory. Remove the named development image afterwards.
