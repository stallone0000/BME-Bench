# Round 2 calibration and validation

The generator uses the two fixed anatomical meshes and nominal/alternate fields. Each master seed spawns eight independent generators. The fixed acquisition settings cover two heads, montage sizes from 50 to 61 and different conductivity, gain and width ranges and reconnection positions. New masters redraw all stochastic inputs including target and background sites and directions, burst and fault positions, missing electrode subsets, gains, pickup patterns and additive noise. Neither implementation reads a master seed, a hidden label or a fixture.

## Design history

The first design used two independent recordings per regime. Initial total-energy gating had poor burst reconstruction. Demixed gating improved it. A projected train-level update reduced pooled burst error on development from 0.342 to 0.165. That method was fixed before the blind experiments. The first blind draw (959900093) passed but had 10.96% to 25.11% headroom. Between-recording variability dominated some stress comparisons. See r2/first/ for this retired experiment and r2/previous/ for the Round 1 files.

The final generator crosses all four stresses with every train, controlling exposure to both burst states, every background and both heads. Each stress has different reference, cable, independent noise and transient contact statistics. There are still eight sessions and 5,120 distinct target maps. The same solver code and 25 raw error comparisons apply. No extra error floor, tolerance, post-hoc censoring or score offset is used.

## Ceilings and blind draws

Development used master 39164072 (devB), with a second calibration draw 240517103 (calB). Each ceiling comes from a weighted mean of development and calibration measurements divided by the desired error-to-ceiling ratio and rounded to five significant digits. Pooled ratios are higher than regime ratios. The implementation checks each pooled limit is strictly lower than the mean of the four corresponding regime limits. See r2/calibrate.py. The final ceiling uses 5% development and 95% mean across all eight calibration suites including development. Divide this estimate by 0.805 for regime limits and 0.812 for pooled limits. The development guardrails were inactive on the final draw. Each freeze hashes the package and controls before drawing a new random seed with secrets.randbelow. Only the master assignment changes in the validation copy. All earlier draws are retained and included in subsequent calibration. No earlier validation draw is labelled unseen after recalibration.

The search stopped at the first freeze whose development and blind validation results both met the 15–24% interval across all 25 locks. This stopping rule selects for the requested interval. The table gives original headroom against the ceilings in effect when each blind draw was made. A binary success can still be outside the authoring target on an individual axis. Earlier draws are disclosed to distinguish finite validation from a guarantee over arbitrary random seeds.

| Freeze | Master | Reward | Minimum % | Maximum % | Use |
|---|---:|---:|---:|---:|---|
| balanced | 272951255 | 1.0 | 11.533 | 24.046 | calibration |
| v2 | 883399958 | 1.0 | 16.581 | 26.485 | calibration |
| v3 | 663112513 | 1.0 | 16.621 | 24.535 | calibration |
| v4 | 115867549 | 1.0 | 20.106 | 29.298 | calibration |
| v5 | 611138391 | 1.0 | 14.177 | 23.375 | calibration |
| v6 | 409728617 | 1.0 | 18.777 | 27.669 | calibration |
| v7 | 206283246 | 1.0 | 16.474 | 23.248 | final holdout |

The file r2/v7/sensitivity.json evaluates all archived balanced-design metrics against the final limits. Every suite would pass the numerical gates. Some earlier draws fall outside the authoring margin interval. These retrospective checks do not count as fresh validations.

The final development and validation suites were each run twice under the same tagged Docker image. The worker repeats the first session after seven other sessions on every run. The two cold runs for each master have identical metric dictionaries. The exact final margins and controls are recorded in r2/v7/evidence.json. Earlier trials provide sensitivity information. The specified margin interval is verified for the reported final development and holdout suites.
