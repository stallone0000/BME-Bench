# Role A verification record

## Experimental path

The task extends a headless upstream visual spelling instrument. The public image has the real 63 × 126 binary table, phase/layout code, repeated frame presentation, marker stream selection and text/backspace handling. The private parent verifies the immutable source prefix and table by SHA-256, executes that prefix independently to drive the EEG phantom and applies every selection through the original marker logic. The child instantiates the edited Speller. Its only incoming trial observations are the next six measured flips and twelve eight-channel samples. No future samples are sent after commitment. Moving a decoder beside the unchanged instrument never connects it to the loop.

The simulator generates overlapping scalp responses to brightness and state transitions. It changes gain, delay and mixing across trials, includes a competing key source, and simulates partial loss of attention, correlated noise and electrode faults. It retains the isolated target signal in the parent. Calibration provides only ten labelled trials. The reference uses robust polyphase response estimation, a temporal covariance prior, spatial reduction in the residual noise metric, incremental alignment over latent delay and gain, marginal key probabilities and sequential stopping. Its prefix reconstruction and strength estimate use conditional response statistics. The decoder is a benchmark addition. See PROVENANCE.md for the scope of the supplied upstream module.

The virtual clock, half-open sampling intervals, trial reset, absence of prehistory, target indexing, argmax tie, earliest and latest commit, probability carry, waveform normalization, log floor and inclusive unrounded thresholds are fixed in CONTRACT.md. A malformed sample, illegal marker, early commit, missing deadline or invalid reconstruction fails the entire run. The checks isolate normal decoder data flow. As in other same-container evaluations, they assume submissions follow the stated ban on inspecting evaluator internals.

## Oracle

Each suite has 96 independently generated sessions and 2,304 online trials. Development uses 132947. The held-out seed is 2001947552, the unsigned first eight hexadecimal digits of the pinned commit. The private heldout directory differs from tests only in that seed. All six losses are lower-is-better. Headroom is 100 × (ceiling − observed) / ceiling. Maxima take the worst regime independently for each metric. Scores in these tables use logged precision.

| Pooled loss | Ceiling | Dev | Margin | Held out | Margin |
|---|---:|---:|---:|---:|---:|
| Exposure | 3.18 | 2.56740451 | 19.26% | 2.55099826 | 19.78% |
| Early Brier | 0.84 | 0.68142565 | 18.88% | 0.67655496 | 19.46% |
| Selection log | 0.804 | 0.66778109 | 16.94% | 0.63089442 | 21.53% |
| Waveform | 0.875 | 0.69882251 | 20.13% | 0.6963965 | 20.41% |
| Strength | 0.272 | 0.2218274 | 18.45% | 0.21436794 | 21.19% |
| Wrong key | 0.173 | 0.14496528 | 16.21% | 0.12717014 | 26.49% |

| Maximum regime mean | Ceiling | Dev | Margin | Held out | Margin |
|---|---:|---:|---:|---:|---:|
| Exposure | 3.65 | 2.958854 | 18.94% | 2.976562 | 18.45% |
| Early Brier | 0.96 | 0.784008 | 18.33% | 0.774436 | 19.33% |
| Selection log | 1.02 | 0.824268 | 19.19% | 0.847634 | 16.90% |
| Waveform | 1.0 | 0.804033 | 19.60% | 0.811945 | 18.81% |
| Strength | 0.33 | 0.264081 | 19.98% | 0.256949 | 22.14% |
| Wrong key | 0.235 | 0.192708 | 18.00% | 0.197917 | 15.78% |

Five continuous pooled losses have 16.94–21.53% headroom across the two suites. Their worst-regime headroom is 16.90–22.14%. Wrong-key outcomes are binary. The development and held-out counts are 334 and 293 of 2,304. The corresponding held-out pooled margin of 26.49% is above the continuous target band and below 28%. A tighter pooled cap to force 24% on 293 would leave under 15% for 334. The per-regime wrong-key cap permits at most 45 mistakes in 192 decisions.

Both pairs reproduce every logged regime and pooled metric. A separate exploratory draw (78315629) showed relatively few mistakes and prompted tighter pooled log and error ceilings before the commit-derived test. The exploratory output is in evidence/. After the first held-out evaluation the regime amplitude cap was tightened from 0.34 to 0.33. No decoder, phantom or seed change was made in that step. The final run logs below are in final/.

| Isolated Docker run | Reward | Seconds | Cgroup peak MiB |
|---|---:|---:|---:|
| dev1 | 1.0 | 30.679 | 87.79 |
| dev2 | 1.0 | 39.033 | 88.90 |
| heldout1 | 1.0 | 33.929 | 87.95 |
| heldout2 | 1.0 | 39.462 | 88.43 |
| nop | 0.0 | 0.549 | 82.02 |
| standalone_bypass | 0.0 | 0.634 | 81.56 |
| decoupled_or_static | 0.0 | 22.859 | 90.82 |
| strong_competent_baseline | 0.0 | 58.630 | 91.21 |

The 600 s verifier allowance is 15.20 times the longest reference verify. All runs used the prescribed ARM64 development image, two CPUs, two threads per configured library, a 3 GiB memory limit, no network and automatic container removal. Timing excludes the build and solution installation. No GPU or compose service is required. An independent in-container check also exercised layout permutation, cyclic frame presentation, marker ordering and backspace on both empty and nonempty fields. Rebuild the tag with the task environment as context, then use the private run script with oracle, oracle heldout or a control name. Run audit.py to reproduce the public hash manifest.

## Mechanical discrimination

The untouched and standalone controls stop at the unimplemented Speller.calibrate method. The latter installs a working decoder class outside the execution path. The static model fits a cued multichannel response and uses nominal flashes with fixed-duration matched scores. The strong implementation fits both brightness and change responses with robust iterated regression, SVD rank reduction, residual covariance whitening, temporal differencing, seven delays, seven gains, likelihood marginalization, dynamic stopping and confidence-weighted reconstruction. It uses the measured flashes. Its subspace estimation precedes whitening and it lacks the reference temporal covariance model. Both numerical controls complete every trial and are graded by the same metrics.
 
| Control | Time | Brier | Log | Wave | Strength | Wrong | Pooled failures | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | — | — | — | — | — | — | interface | — |
| standalone_bypass | — | — | — | — | — | — | interface | — |
| decoupled_or_static | 4.2 | 1.35968624 | 7.27805012 | 1.50105898 | 0.28219039 | 0.63671875 | 6 | 12 |
| strong_competent_baseline | 3.19305556 | 0.84084798 | 1.153666 | 0.95059454 | 0.28521625 | 0.24305556 | 6 | 6 |

| Regime | Dominant challenge | Strong control ceiling violations |
|---:|---|---|
| 0 | Mixed nuisance | Selection log, Wrong key |
| 1 | Latency excursion | Selection log, Strength, Wrong key |
| 2 | Alpha interference | Selection log, Wrong key |
| 3 | Blink clusters | Selection log, Waveform, Strength, Wrong key |
| 4 | Electrode pops | none |
| 5 | Frame holds | none |
| 6 | Distractor fixation | none |
| 7 | Gain modulation | Selection log, Wrong key |
| 8 | Scalp drift | Selection log |
| 9 | Timing and rhythm | Selection log |
| 10 | Fatigue and artifacts | Selection log, Waveform, Wrong key |
| 11 | Mixed drift and distraction | none |

These are measured engineering controls. No live frontier-agent trial or clinical validation was performed.
