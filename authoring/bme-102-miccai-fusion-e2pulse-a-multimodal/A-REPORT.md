# Role A repair verification

The former 75/75 controls exposed weak discrimination. Independent decoder residuals masked sensor errors. The revised waveform and slope scores combine decoder RMS with six times calibrated sensor RMS in quadrature. Timing and registration now have independent sub-frame budgets. The contract gives exact formulas and limits.

The 12 acquisition families retain the previous 60 seeds, originally screened for compatibility with the frozen decoder. No records were removed based on solver output. Each now has five bilateral interruptions near beat landmarks, five additional nominal samples per interruption and 25 local disturbances per camera with increased amplitude variance. Quantization, varying spatial gain, burst overlap, independent recovery and offset interpolation interact with the missing pulse morphology. This is synthetic engineering validation only.

## Critical path

The two required methods are checked against the starter and invoked in sequence by the isolated worker. The reference uses robust spatial consensus with temporal evidence, then profiles a regularized pulse estimate against clock changes and updates a record-specific beat template. The independent parent runs the upstream dataset and generator from the image on every prediction. Both 320-sample branches feed channel gating, attention and three paired skip connections. All six metrics use this output or its calibrated inputs. See PROVENANCE.md for the source crosswalk. No patient data or training at evaluation time.

## ARM64 Docker

The authorized imaging base runs inference on CPU. No GPU reservation or VRAM is needed. check.sh uses disposable offline containers with two CPUs and a 2800 MiB cgroup limit. The solved smoke fixture passed. Both runs agreed exactly on all metrics, integrity values and replay. Logs are checks/<name>.log. The build log is checks/repair-build.log.

Slower verification 7.425 s gives 80.8× timeout coverage. Peak container memory across oracle runs was 759,496,704 bytes.

## Oracle margins

Headroom is 100 × (limit − measured) / limit. Regime values are the largest of the twelve means for each axis. Integrity uses single-record maxima.

| Axis | Pooled | Limit | Margin | Worst regime or record | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Waveform + optical | 0.15196657 | 0.182 | 16.50% | 0.19726307 | 0.237 | 16.77% |
| Slope + event | 0.05290010 | 0.0635 | 16.69% | 0.06847497 | 0.082 | 16.49% |
| Spectrum | 0.03560103 | 0.0425 | 16.23% | 0.03863930 | 0.0465 | 16.90% |
| Timing ms | 0.89700445 | 1.075 | 16.56% | 1.66666667 | 2.0 | 16.67% |
| Registration ms | 0.66596418 | 0.797 | 16.44% | 1.03881024 | 1.25 | 16.90% |
| Rebound | 0.02141272 | 0.0257 | 16.68% | 0.02662337 | 0.032 | 16.80% |
| Amplitude | — | — | — | 2.55605570 | 3.1 | 17.55% |
| Slew | — | — | — | 0.58842610 | 0.71 | 17.12% |
| Count discrepancy | — | — | — | 0.00000000 | 1 | 100.00% |

Execution, finite shape and range checks and exact replay are binary. Count discrepancy is discrete. Offset endpoints ±5 are valid physical inputs and outputs.

## Mechanical gate

Regime counts exclude separate record integrity checks. Double failures count regimes over at least two axis limits. Unimplemented integrations fail before scoring.

| Run | Reward | Passed | Failed | Failed regimes | Double failures | Pooled failed axes | Seconds |
|---|---:|---:|---:|---:|---:|---|---:|
| oracle1 | 1.0 | 75 | 0 | 0 | 0 | none | 7.425 |
| oracle2 | 1.0 | 75 | 0 | 0 | 0 | none | 7.293 |
| nop | 0.0 | 0 | 1 | — | — | — | 0.476 |
| standalone_bypass | 0.0 | 0 | 1 | — | — | — | 0.862 |
| decoupled_or_static | 0.0 | 61 | 14 | 12 | 12 | Waveform + optical, Slope + event, Spectrum, Timing ms, Registration ms, Rebound | 4.753 |
| strong_competent_baseline | 0.0 | 64 | 11 | 10 | 9 | Waveform + optical, Slope + event, Spectrum, Timing ms, Registration ms | 4.169 |
| strong | 0.0 | 63 | 12 | 10 | 9 | Waveform + optical, Slope + event, Spectrum, Timing ms, Registration ms | 4.555 |
| multiscale | 0.0 | 63 | 12 | 10 | 8 | Waveform + optical, Slope + event, Spectrum, Timing ms, Registration ms | 4.888 |
| joint_smooth | 0.0 | 66 | 9 | 8 | 6 | Waveform + optical, Slope + event, Spectrum, Timing ms, Registration ms | 5.565 |
| no_prior | 0.0 | 72 | 3 | 2 | 1 | Slope + event | 6.049 |
| independent_strong | 0.0 | 62 | 13 | 11 | 8 | Waveform + optical, Slope + event, Spectrum, Timing ms, Registration ms | 4.567 |

The standalone control supplies an independent reconstruction CLI without implementing either method. The static control omits dynamic registration. The competent control combines robust spatial regression, bounded derivative alignment and a joint exposure-aware sparse inverse. The strong and multiscale estimators match the independent archived source files byte for byte. The joint smoother estimates offsets and waveform together. The no_prior ablation retains the reference spatial and clock estimation but omits beat recurrence.

## Control pooled errors

| Run | Waveform | Slope | Spectrum | Timing ms | Registration ms | Rebound |
|---|---:|---:|---:|---:|---:|---:|
| oracle1 | 0.15196657 | 0.05290010 | 0.03560103 | 0.89700445 | 0.66596418 | 0.02141272 |
| oracle2 | 0.15196657 | 0.05290010 | 0.03560103 | 0.89700445 | 0.66596418 | 0.02141272 |
| decoupled_or_static | 1.54998357 | 0.33329750 | 0.12658295 | 11.65226673 | 29.74568312 | 0.06362977 |
| strong_competent_baseline | 0.41368319 | 0.09965584 | 0.04783845 | 1.53695417 | 1.27434411 | 0.02524913 |
| strong | 0.35328815 | 0.08726460 | 0.04401145 | 1.36978433 | 1.13361864 | 0.02315862 |
| multiscale | 0.35192256 | 0.08696514 | 0.04396600 | 1.38146863 | 0.97033192 | 0.02309813 |
| joint_smooth | 0.32256251 | 0.08569616 | 0.04397173 | 1.40460328 | 0.85286792 | 0.02315302 |
| no_prior | 0.17902076 | 0.06763457 | 0.03779865 | 1.00805834 | 0.65555112 | 0.02185377 |
| independent_strong | 0.35450181 | 0.08887042 | 0.04426897 | 1.41988029 | 1.25903066 | 0.02347126 |
