# Role A repair and verification

## Why the task changed

The earlier engineering audit passed. The later final adjudication invalidated the difficulty result. The round-zero submission met all five original mean limits and all twelve regime limits in the independent reconstruction. Its 585 s watchdog exit cannot establish a biomedical failure. This handoff supersedes the original Role A report. It leaves the historical B, C and Harbor records intact. A fresh independent gate is still required.

The revised evaluation retains all twelve acquisition domains and 96 independent subjects. Each contributes 16 five-second epochs, for 1,536 scored epochs and 12,288,000 raw lead samples. The development suite uses the revised hidden generator with its default salt. Each subject now has more faint epochs with lower event amplitudes. Bursts can place a subsequent spike in the preceding rebound on the same side. These overlap in the signed source waveform before mixing. There is also bilateral recruitment. The same lead drift, contact outages, colored noise, waxing rhythms, eye activity, recurrent cardiac pickup, EMG, electrode jumps and rail clipping act on the mixture. The contact, morphology, low-SNR and combined regimes exercise multiple confounders simultaneously.

The sixth ratio measures missing deflection within weak epochs, using the same signed interval projection as global loss. Reducing estimated amplitudes to avoid false positives raises this ratio. Raising them indiscriminately increases spurious voltage and total weak error, including on inactive sides. The six means and 72 individual ratios must all pass. Signal, source, sample, endpoint, weak-mask, exact-boundary, probe and runtime conventions are in the contract. The interface smoke has no target or scores.

## Biomedical computation

The reduced checkpoint has 6,849 parameters in three channel-conditioned residual layers with width eight and state dimension 16. Private pretraining used a 50-step cosine schedule, velocity MSE and 1,200 deterministic AdamW updates on synthetic 200 Hz windows. First and last hundred-update losses were 0.26964 and 0.08489. Verification uses the frozen checkpoint. No patient data or clinical performance claim is involved.

The verifier runs companding, step and lead conditioning, bidirectional diagonal state-space kernels with zero-order hold and FFT convolution, gated residual extraction and four-sample mean and sample-SD pooling. All test observations come through these modules. The downstream API receives pooled features and two calibration arrays. The reference fits a regularized nonlinear inverse using its own probe signals, detects poor contacts from the within-pool gate deviations, suppresses spectral lines and estimates a recurrent transient field using cross-epoch spatial residuals. Iteratively weighted spatial fits separate bilateral activity and artifacts. A whitened morphology bank integrates sub-pool phase and dilation, fits rebound strength and delay, then removes and refits nearby contributions in pooled observation coordinates. This last step allows the second event to change the first estimate. No regime identifiers, truth arrays or test generator enter the solution.

The pinned checkout and paper remain read-only symlinks. The numerical comparison loads identical parameters into the shipped and original code using the upstream CPU fallback. Only optional logging and unrelated training dependencies are bypassed. All 192,000 pooled gate values and 16,000 velocity values agreed exactly on the comparison probes. See PROVENANCE.md, pretrain.log and runs/repair/equivalence.log. The CPU fallback suffices despite the seed's GPU suggestion.

## Verification protocol

The verifier checks the immutable model files and classifier prefix, initializes the reducer once, checks signal versus zero-input token sensitivity, interleaved repeatability, inactive batches, input and model integrity, workspace stability and resource bounds. Returned arrays are copied at call time so a reused output buffer cannot overwrite a prior prediction. The supplementary Docker checks independently recompute the metrics with a different smoothing implementation, including impulses on the first and last sample, 52 µV and its next representable neighbor, zero and opposite-sign predictions, and voltage and slew equality and violations.

The 1,170 s measured verification allowance is nested inside a 1,185 s process watchdog with a ten-second termination grace and a 1,200 s Harbor limit. Containers use the authorized ARM64 image, no network or GPU, a two-CPU quota, two-thread numerical environment limits and a 3 GiB cgroup limit without additional swap. The verifier defaults to one PyTorch compute thread for small FFTs under contention. The contract allows up to two. Timing measures verification, excluding build and installation. Both verifier peak RSS and the container memory counter are recorded. The reported timeout factor uses the smaller measured allowance.

The main scripts are gate.sh for build, numerical checks, equivalence and two oracle pairs, controls.sh for negative controls, audit.py for the public manifest and report.py for report and status validation. Run these from the authoring directory, then remove the task-specific dev tag. The earlier development scripts using phantom.py and evaluate.py belong to round zero. All current verification runs use tests/test.sh and the independent phantom suite. The fresh pair changes only the generator's default salt in a private temporary copy of the tests. The probe and scored subjects are regenerated. Prediction hashes cover all 96 scored outputs in regime and subject order after conversion to contiguous float64.

Final build `sha256:d5e9efa495f602b465dd776bbb28c8d8c38167d895d1552f01542bff41893133`. Reference SHA-256 `b4ec010b180ebd761030f56d2ea9030c47ca95bf3db005aa4b8dbc58e1a1846f`. The development salt is 20260301. Calibration also used 70001337. The fresh salt 447372694 was drawn after fixing the solver and thresholds. Headroom is 100 × (1 − observation / ceiling). A maximum is the largest ratio in the column across all twelve regimes. For each axis the binding reserve is the smaller of the mean and worst-regime reserves. Voltage, slew, time and memory are hard guards.

## Determinism and resources

| Run | Checks | Reward | Seconds | Time factor | Peak RSS MiB | Cgroup GiB | Prediction SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| dev1 | 29/29 | 1.0 | 83.332 | 14.04× | 825.33 | 0.582 | `c77daf1b670effcce4f266e42bddd0301d7dceb27387d74244452f2ef68302f4` |
| dev2 | 29/29 | 1.0 | 89.153 | 13.12× | 793.07 | 0.551 | `c77daf1b670effcce4f266e42bddd0301d7dceb27387d74244452f2ef68302f4` |
| fresh1 | 29/29 | 1.0 | 78.986 | 14.81× | 824.61 | 0.591 | `e829dcf9655118977aa4888fbef091772160b88a092454d02a24d07dbc925e4e` |
| fresh2 | 29/29 | 1.0 | 63.360 | 18.47× | 793.36 | 0.551 | `e829dcf9655118977aa4888fbef091772160b88a092454d02a24d07dbc925e4e` |

## Development

| Error | Mean | Limit | Reserve | Maximum | Cap | Reserve |
|---|---:|---:|---:|---:|---:|---:|
| Lost deflection | 0.214847 | 0.268 | 19.83% | 0.277736 | 0.333 | 16.60% |
| Extraneous voltage | 0.178427 | 0.228 | 21.74% | 0.216304 | 0.282 | 23.30% |
| Slope | 0.350377 | 0.441 | 20.55% | 0.410243 | 0.516 | 20.50% |
| Slow component | 0.272580 | 0.342 | 20.30% | 0.333994 | 0.408 | 18.14% |
| Weak activity | 0.451479 | 0.564 | 19.95% | 0.513584 | 0.646 | 20.50% |
| Weak loss | 0.323313 | 0.400 | 19.17% | 0.372475 | 0.466 | 20.07% |

Across all six axes the binding reserve ranges from 16.60% to 21.74%. All 96 scored calls and the interface, integrity and sensitivity probes passed. The scored maximum voltage was 109.1435 µV of 130 (16.04% reserve). Maximum slew was 40.7957 µV/sample of 65 (37.24% reserve).

| Regime | Lost | Extra | Slope | Slow | Weak | Weak loss | Over cap |
|---|---:|---:|---:|---:|---:|---:|---|
| R01_nominal_clinical | 0.195090 | 0.153941 | 0.310949 | 0.243754 | 0.402141 | 0.302814 | none |
| R02_colored_bg_rhythms | 0.214236 | 0.181219 | 0.351063 | 0.273748 | 0.464444 | 0.322568 | none |
| R03_ocular_contamination | 0.210481 | 0.180540 | 0.344830 | 0.269768 | 0.457385 | 0.330021 | none |
| R04_recurring_pulse | 0.205718 | 0.174319 | 0.339730 | 0.261118 | 0.456127 | 0.327437 | none |
| R05_muscle_bursts | 0.200800 | 0.157456 | 0.325645 | 0.246807 | 0.454778 | 0.329222 | none |
| R06_electrode_jumps | 0.199032 | 0.161348 | 0.325490 | 0.246864 | 0.421747 | 0.300933 | none |
| R07_lead_drift | 0.201513 | 0.159202 | 0.326479 | 0.248423 | 0.408727 | 0.289216 | none |
| R08_contact_loss | 0.277736 | 0.198725 | 0.410243 | 0.333994 | 0.513584 | 0.372475 | none |
| R09_bilateral_overlap | 0.214567 | 0.166386 | 0.339324 | 0.262241 | 0.418624 | 0.302100 | none |
| R10_morphology_shift | 0.209752 | 0.192858 | 0.350169 | 0.287245 | 0.475034 | 0.348219 | none |
| R11_low_snr_faint | 0.214978 | 0.216304 | 0.397766 | 0.294182 | 0.449896 | 0.311101 | none |
| R12_compound_adversarial | 0.234260 | 0.198825 | 0.382840 | 0.302815 | 0.495260 | 0.343655 | none |
| Mean | 0.214847 | 0.178427 | 0.350377 | 0.272580 | 0.451479 | 0.323313 | none |

## Fresh subjects

| Error | Mean | Limit | Reserve | Maximum | Cap | Reserve |
|---|---:|---:|---:|---:|---:|---:|
| Lost deflection | 0.214827 | 0.268 | 19.84% | 0.248701 | 0.333 | 25.31% |
| Extraneous voltage | 0.178915 | 0.228 | 21.53% | 0.209833 | 0.282 | 25.59% |
| Slope | 0.346998 | 0.441 | 21.32% | 0.394800 | 0.516 | 23.49% |
| Slow component | 0.275164 | 0.342 | 19.54% | 0.312516 | 0.408 | 23.40% |
| Weak activity | 0.443388 | 0.564 | 21.39% | 0.490095 | 0.646 | 24.13% |
| Weak loss | 0.320403 | 0.400 | 19.90% | 0.354897 | 0.466 | 23.84% |

Across all six axes the binding reserve ranges from 19.54% to 21.53%. All 96 scored calls and the interface, integrity and sensitivity probes passed. The scored maximum voltage was 112.0 µV of 130 (13.85% reserve). Maximum slew was 39.3353 µV/sample of 65 (39.48% reserve).

| Regime | Lost | Extra | Slope | Slow | Weak | Weak loss | Over cap |
|---|---:|---:|---:|---:|---:|---:|---|
| R01_nominal_clinical | 0.190716 | 0.153905 | 0.303992 | 0.242249 | 0.398285 | 0.294324 | none |
| R02_colored_bg_rhythms | 0.210961 | 0.186646 | 0.348158 | 0.272586 | 0.450651 | 0.317487 | none |
| R03_ocular_contamination | 0.209872 | 0.160186 | 0.321603 | 0.261859 | 0.420991 | 0.316398 | none |
| R04_recurring_pulse | 0.206910 | 0.176402 | 0.348796 | 0.256551 | 0.431838 | 0.305884 | none |
| R05_muscle_bursts | 0.197463 | 0.170355 | 0.326979 | 0.257084 | 0.422053 | 0.298442 | none |
| R06_electrode_jumps | 0.206949 | 0.167239 | 0.332655 | 0.259161 | 0.408278 | 0.292838 | none |
| R07_lead_drift | 0.207472 | 0.175294 | 0.337192 | 0.264042 | 0.446987 | 0.318560 | none |
| R08_contact_loss | 0.248701 | 0.180977 | 0.378998 | 0.304271 | 0.483649 | 0.339256 | none |
| R09_bilateral_overlap | 0.221120 | 0.172684 | 0.348453 | 0.273602 | 0.456960 | 0.330768 | none |
| R10_morphology_shift | 0.203845 | 0.191625 | 0.338122 | 0.288706 | 0.455326 | 0.341247 | none |
| R11_low_snr_faint | 0.233639 | 0.201838 | 0.384227 | 0.309333 | 0.455547 | 0.334727 | none |
| R12_compound_adversarial | 0.240271 | 0.209833 | 0.394800 | 0.312516 | 0.490095 | 0.354897 | none |
| Mean | 0.214827 | 0.178915 | 0.346998 | 0.275164 | 0.443388 | 0.320403 | none |

The fresh mean limits bind first on every axis. Three secondary guards exceed 24% headroom on this draw (lost deflection, extraneous voltage and weak activity). The largest such reserve is 25.59%. The ceilings were kept fixed after the draw.

## Negative controls

The untouched starter raises at the extension point. The standalone voltage inverse never hooks into the supplied reducer and leaves an unauthorized file. The static control probes only the first layer and interpolates a nominal spatial inverse. The calibration-only control implements both calls with a uniform-time prior that cannot distinguish token inputs. The competent control uses every layer, ridge inversion, spectral attenuation, contact reliability, ocular separation, four Huber spatial updates, temporal whitening and nine dilation levels at four phases. The single-event control is the previous full oracle with explicit pulse estimation and slow-wave fitting. It lacks the new overlapping-event refit.

The round-zero control reconstructs the actual solver edits at trajectory indices 11, 17, 21, 43, 52, 56, 60, 71, 75, 82, 92 and 102. Its installation checks the intermediate 492-line decoder. It uses iterative latent inversion with L-BFGS, spatial noise precision, recurring map estimation, contact restoration and covariance-weighted morphology pursuit. It receives the same inputs as all other controls.

The replay started before final limit selection, using the revised generation and scoring code, two PyTorch threads, and the longer watchdog. Its initial raw receipt is r0.json. The image's public scoring documentation was subsequently updated and the verifier's default PyTorch thread count reduced. The table below re-evaluates the twelve full-precision metric vectors against the published limits. Neither the acquired signals nor the replay implementation changed. This is a rescoring of a completed Docker run. It is separate from a new blind Harbor trial.

| Control | Checks passed | Failed means | Regimes failed | At least two failed axes | Seconds | Reward |
|---|---:|---|---:|---:|---:|---:|
| nop | 4/6 | Interface stop | — | — | 0.397 | 0.0 |
| standalone_bypass | 3/6 | Interface stop | — | — | 1.479 | 0.0 |
| decoupled_or_static | 12/29 | lost_deflection, extraneous_voltage, slope, slow_component, weak_activity | 12/12 | 12/12 | 60.336 | 0.0 |
| calibration_only | 11/29 | lost_deflection, slope, slow_component, weak_activity, weak_loss | 12/12 | 12/12 | 53.970 | 0.0 |
| strong_competent_baseline | 12/29 | lost_deflection, extraneous_voltage, slope, slow_component, weak_activity, weak_loss | 11/12 | 8/12 | 84.835 | 0.0 |
| single_event | 15/29 | lost_deflection, slow_component, weak_loss | 11/12 | 3/12 | 71.953 | 0.0 |
| r0 | 14/29 | lost_deflection, weak_activity, weak_loss | 12/12 | 5/12 | 1130.036 | 0.0 |

### Control means

| Control | Lost | Extra | Slope | Slow | Weak | Weak loss |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.283096 | 0.811709 | 1.016374 | 0.849821 | 1.505214 | 0.361464 |
| calibration_only | 0.984652 | 0.069200 | 1.000022 | 0.990759 | 0.996329 | 0.972579 |
| strong_competent_baseline | 0.329675 | 0.295180 | 0.540660 | 0.438998 | 0.706322 | 0.441813 |
| single_event | 0.331888 | 0.154922 | 0.413419 | 0.368543 | 0.556020 | 0.479357 |
| r0 | 0.289321 | 0.132383 | 0.355743 | 0.332513 | 0.638924 | 0.601733 |

### strong_competent_baseline

| Regime | Lost | Extra | Slope | Slow | Weak | Weak loss | Over cap |
|---|---:|---:|---:|---:|---:|---:|---|
| R01_nominal_clinical | 0.299010 | 0.266126 | 0.480243 | 0.402944 | 0.664621 | 0.427091 | weak_activity |
| R02_colored_bg_rhythms | 0.346479 | 0.252249 | 0.493411 | 0.433365 | 0.643899 | 0.428665 | lost_deflection, slow_component |
| R03_ocular_contamination | 0.327439 | 0.362106 | 0.614438 | 0.481290 | 0.822230 | 0.465636 | extraneous_voltage, slope, slow_component, weak_activity |
| R04_recurring_pulse | 0.304624 | 0.356780 | 0.578951 | 0.457126 | 0.812461 | 0.452855 | extraneous_voltage, slope, slow_component, weak_activity |
| R05_muscle_bursts | 0.307290 | 0.250928 | 0.477497 | 0.392430 | 0.664702 | 0.436249 | weak_activity |
| R06_electrode_jumps | 0.319170 | 0.205218 | 0.433865 | 0.381347 | 0.591664 | 0.428092 | none |
| R07_lead_drift | 0.327935 | 0.277975 | 0.529573 | 0.417047 | 0.672718 | 0.413426 | slope, slow_component, weak_activity |
| R08_contact_loss | 0.422284 | 0.258744 | 0.572802 | 0.492888 | 0.690743 | 0.502386 | lost_deflection, slope, slow_component, weak_activity, weak_loss |
| R09_bilateral_overlap | 0.300364 | 0.266060 | 0.490338 | 0.393697 | 0.648448 | 0.406921 | weak_activity |
| R10_morphology_shift | 0.318857 | 0.374451 | 0.624529 | 0.474491 | 0.834129 | 0.442922 | extraneous_voltage, slope, slow_component, weak_activity |
| R11_low_snr_faint | 0.322485 | 0.365573 | 0.623963 | 0.475386 | 0.702371 | 0.421226 | extraneous_voltage, slope, slow_component, weak_activity |
| R12_compound_adversarial | 0.360169 | 0.305951 | 0.568307 | 0.465959 | 0.727883 | 0.476283 | lost_deflection, extraneous_voltage, slope, slow_component, weak_activity, weak_loss |
| Mean | 0.329675 | 0.295180 | 0.540660 | 0.438998 | 0.706322 | 0.441813 | lost_deflection, extraneous_voltage, slope, slow_component, weak_activity, weak_loss |

### r0

| Regime | Lost | Extra | Slope | Slow | Weak | Weak loss | Over cap |
|---|---:|---:|---:|---:|---:|---:|---|
| R01_nominal_clinical | 0.249739 | 0.102448 | 0.307381 | 0.279028 | 0.551177 | 0.527200 | weak_loss |
| R02_colored_bg_rhythms | 0.270051 | 0.113710 | 0.322889 | 0.305218 | 0.612569 | 0.585859 | weak_loss |
| R03_ocular_contamination | 0.272463 | 0.124763 | 0.331754 | 0.315965 | 0.637721 | 0.603503 | weak_loss |
| R04_recurring_pulse | 0.285889 | 0.119053 | 0.339572 | 0.319006 | 0.638922 | 0.608380 | weak_loss |
| R05_muscle_bursts | 0.241631 | 0.179337 | 0.389925 | 0.310888 | 0.668123 | 0.587679 | weak_activity, weak_loss |
| R06_electrode_jumps | 0.282923 | 0.153050 | 0.359694 | 0.336693 | 0.696588 | 0.637588 | weak_activity, weak_loss |
| R07_lead_drift | 0.261985 | 0.124597 | 0.320914 | 0.304149 | 0.594176 | 0.557867 | weak_loss |
| R08_contact_loss | 0.373562 | 0.116061 | 0.412992 | 0.402518 | 0.633742 | 0.615390 | lost_deflection, weak_loss |
| R09_bilateral_overlap | 0.283038 | 0.110876 | 0.338155 | 0.308992 | 0.630634 | 0.605849 | weak_loss |
| R10_morphology_shift | 0.314873 | 0.118630 | 0.356009 | 0.357738 | 0.686496 | 0.659807 | weak_activity, weak_loss |
| R11_low_snr_faint | 0.304584 | 0.139590 | 0.365706 | 0.354087 | 0.559414 | 0.529611 | weak_loss |
| R12_compound_adversarial | 0.331109 | 0.186482 | 0.423931 | 0.395879 | 0.757528 | 0.702059 | weak_activity, weak_loss |
| Mean | 0.289321 | 0.132383 | 0.355743 | 0.332513 | 0.638924 | 0.601733 | lost_deflection, weak_activity, weak_loss |

All results above are engineering measurements on deterministic synthetic subjects. The prior submission finished within budget and exceeded biomedical limits. This demonstrates a reconstruction failure on the new distribution. A future agent may choose a different approach. Role B should independently repeat the controls and oracle using the revised six-axis contract and the expanded clock budget before a new gate.
