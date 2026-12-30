# Role A verification, Round 1

## Acquisition and upstream grounding

The task is one EEG-to-image system. Its six-run interface preserves the original signatures. Every run now contains an attended target and a recurring unattended foil. Both produce stimulus-locked responses. An additive attention potential helps distinguish them. A counterbalanced display scheduler couples their positions while preserving the supplied target transition probabilities. The 30 ordered states allow up to 729,000,000 six-run histories compared with 46,656 single-track histories. The protocol includes sparse transitions.

Known polarity reversals act on the visual drives. Each flash also leaves a decaying signed adaptation state that affects all later flashes in the run. Recovery, colored noise, joint artifacts, missing leads, the unmodulated attention potential and superposed one-second responses all enter the same measured EEG. The first four-run call sees no future measurements. The verifier copies both returned arrays before the final six-run call. The two deadlines contribute equally to probability losses and have separate coordinate ceilings. All image scores use the final release. Root Brier and log loss penalize poor calibration, while localized contrast charges the decoder for putting image energy in the wrong event slot.

The 200 Hz epoch conventions, repeated visual presentation and neural conditioning follow the upstream system. The frozen model code and 76,049 numeric parameters match the archive. The two-block transformer, level mask, projected start, soft codebook readout and cumulative multiscale residual quantizer stay on the scored path. The verifier checks all four maps through masked forward evaluation, checks execution of every attention block and the quantizer, and tests sensitivity to changed head weights. The calibration and reduced model use signed contrast screens. The scheduler, sensor model, foil, adaptation, attention waveform and scoring ceilings are research simulations. No patient data or clinical claims are involved. PROVENANCE.md records source mapping and differences from the paper.

## Reference and numerical checks

The oracle transforms the evoked design for each polarity and adaptation history, whitens live observations and integrates nuisance and distractor drives. It accounts for both the cue's likelihood and its effect on the drive estimates. The 16-dimensional conditional information matrix retains target–foil cross terms. All-pairs evidence ranks histories in a beam of 128. Joint Gaussian integration and normalization are exact on the retained support. Truncation and a 2% uniform event tail are approximations. The solution uses no hidden labels, test files, training or fitted per-regime parameters.

The private dev/check.py builds a dense, two-run observed covariance directly from unit impulses and the stationary sensor law. It checks conditional target means, centered joint log likelihoods, interaction scores and marginal consistency of the pair scheduler. The tolerance for the sensor-domain comparison is 1e−7. See smoke.log for the observed difference and public interface result. The sole public smoke uses zeros and uniform schedules. Frozen digests, staged imports, early snapshots, repeat calls, singleton and near-degenerate sensor cases, renderer consistency, model immutability, RSS and the two sets of ceilings are all hard gates.

## Calibration and holdout

Six equipment profiles cover rapid presentation, highly correlated background noise, large ocular and drift artifacts, lead dropout with low initial gain, high scatter with sparse scheduling, and combined stress. The first 640-group calibration had only 9.94% margin on one additional cohort's log-loss ceiling. A 1,280-group development run also passed, but high-scatter log loss varied from 0.475 to 0.571 on a second pair of cohorts. These exploratory runs are recorded under dev/first/ and dev/second_gate/. To stabilize that regime we used all four development cohorts there, adjusted its response norm from 4.83 to 4.90 and its scatter from 0.53 to 0.52, and recalibrated the budgets. Each of the other five profiles uses two development cohorts. All profiles contribute equally regardless of group count.

The final development offsets are 932030, 53711271, 38124079 and 67634329. With these fixed acquisition parameters a further calibration run passed, but two individual rapid-presentation margins exceeded 28%. The per-regime coordinate and log-loss ceilings were tightened from 0.622 to 0.615 and 0.620 to 0.607 respectively. Model code, equipment settings, all six risk definitions and all pooled limits remained fixed. The earlier records are retained in dev/third_gate/.

The final independent holdout uses 135436450, 129743394, 127533203, 155884740. The first two offsets apply throughout, the second two add independent groups to the high-scatter profile. Only the seed tuple differs. Each draw covers the recurring codes, paths, distractors, scatter, nuisance coefficients and sensor noise under the same calibrated equipment and scheduling laws. The holdout does not test new hardware. Each suite contains 8,960 groups, 53,760 EEG runs, 53,760 final render conditions and 215,040 cumulative maps. Early readouts reuse each group's first four runs. All limits apply before rounding.

## Control design

* **r0_winner** installs the solver's two actual files. The recorded patches applied to the archived starter reproduce them byte for byte, as checked by a-controls/r0_winner/check.py. This control retains the exact six-slot Bayesian path enumeration and the solver's original masked-prefix renderer.
* **strong_competent_baseline** uses the same full calibrated sensor likelihood as the oracle. It computes the exact two-run interaction for every adjacent pair of runs and all 900 ordered-state links. Forward-backward smoothing of that chain uses the full pair schedule. It fuses continuous information using smoothed state weights and conditions its reconstruction on the initial target slot. This approximation loses long-range evidence shared by nonadjacent runs.
* **decoupled_or_static** corrects polarity, adaptation, attention offsets and colored noise. It integrates the foil as independent across runs and performs exact enumeration of target paths using the original solver's summation. This isolates the importance of joint association.
* **standalone_bypass** uses the complete reference inference and a multiresolution direct screen reconstruction. The monitored renderer rejects its missing backbone calls.
* **nop** leaves both starter methods untouched.

## Oracle margins

For each error the margin is 100 × (1 − measured / ceiling). The regime rows use the largest error on that axis, independently for each suite. Each value agrees at full reported precision between repeated containers, including all individual regime scores.

|Lock|Axis|Ceiling|Development|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
|pooled|early|0.768|0.618074|19.52%|0.617955|19.54%|
|pooled|coord|0.601|0.483383|19.57%|0.488982|18.64%|
|pooled|brier|0.612|0.494007|19.28%|0.497640|18.69%|
|pooled|logloss|0.592|0.474071|19.92%|0.479420|19.02%|
|pooled|contrast|0.367|0.293981|19.90%|0.298044|18.79%|
|pooled|loc|0.400|0.323249|19.19%|0.326053|18.49%|
|regime|early|0.785|0.637958|18.73%|0.633167|19.34%|
|regime|coord|0.615|0.501855|18.40%|0.503664|18.10%|
|regime|brier|0.626|0.503497|19.57%|0.522037|16.61%|
|regime|logloss|0.607|0.497174|18.09%|0.498667|17.85%|
|regime|contrast|0.379|0.309444|18.35%|0.304816|19.57%|
|regime|loc|0.412|0.336729|18.27%|0.333389|19.08%|

The 24 binding margins span 16.61% to 19.92%. Across all 72 individual regime margins the range is 16.61% to 25.70%.

## Docker receipts

|Run|Reward|Checks passed|Wall seconds|600 s / wall|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|
|reference1|1.0|30/30|80.955|7.41×|1821.70|
|reference2|1.0|30/30|61.946|9.69×|1821.46|
|fresh1|1.0|30/30|78.555|7.64×|1810.18|
|fresh2|1.0|30/30|63.152|9.50×|1818.06|
|r0_winner|0.0|18/30|93.358|6.43×|1560.52|
|strong_competent_baseline|0.0|21/30|61.719|9.72×|1693.57|
|decoupled_or_static|0.0|18/30|76.221|7.87×|1557.61|
|standalone_bypass|0.0|12/25|42.702|14.05×|1774.05|
|nop|0.0|11/25|10.872|55.19×|1450.83|

Elapsed time brackets the entire test shell, including interpreter startup. The independent resource check uses process peak resident memory. Each receipt under runs/ contains reward, timing, cgroup peak and the complete verifier JSON. A failed renderer or missing implementation prevents the six pooled evaluations, producing one incomplete-suite failure instead.

## Quantitative controls

All three numerical controls pass the interface, boundary, determinism and backbone checks. Their errors below are pooled.

|Control|early|coord|brier|logloss|contrast|loc|Regimes failed|
|---|---:|---:|---:|---:|---:|---:|---:|
|r0_winner|1.265771|1.303987|1.018450|2.885235|0.763264|0.754706|6/6|
|strong_competent_baseline|0.667311|0.564851|0.617737|0.752908|0.343202|0.408118|6/6|
|decoupled_or_static|0.772062|0.750665|0.748882|1.330446|0.448057|0.470851|6/6|

### Adjacent-run baseline by regime

|Family|early|coord|brier|logloss|contrast|loc|Missed ceilings|
|---|---:|---:|---:|---:|---:|---:|---|
|rapid_rsvp|0.656344|0.547961|0.612141|0.737775|0.331838|0.417316|logloss, loc|
|colored_noise|0.687803|0.577329|0.621158|0.782420|0.350743|0.409161|logloss|
|severe_nuisance|0.658286|0.555239|0.622471|0.752242|0.336213|0.402824|logloss|
|dropout_gain|0.667348|0.545221|0.595711|0.678093|0.329687|0.399542|logloss|
|scatter_markov|0.694635|0.599475|0.635327|0.813963|0.366279|0.417253|brier, logloss, loc|
|combined_stress|0.639450|0.563880|0.619617|0.752954|0.344451|0.402612|logloss|

## Individual regime margins

Each cell is the percentage below the individual ceiling. The binding regime for each metric has the smallest percentage in its column within that suite.

|Suite|Family|early|coord|brier|logloss|contrast|loc|
|---|---|---:|---:|---:|---:|---:|---:|
|reference1|rapid_rsvp|22.77%|25.45%|22.86%|24.57%|25.60%|22.53%|
|reference1|colored_noise|19.48%|19.40%|21.31%|18.09%|20.39%|20.06%|
|reference1|severe_nuisance|22.49%|21.66%|19.57%|21.58%|23.24%|23.01%|
|reference1|dropout_gain|20.81%|21.42%|21.14%|25.70%|23.78%|21.78%|
|reference1|scatter_markov|18.73%|18.40%|21.17%|19.74%|18.35%|18.27%|
|reference1|combined_stress|23.30%|22.07%|20.47%|21.71%|23.24%|23.59%|
|fresh1|rapid_rsvp|21.29%|22.99%|19.90%|18.53%|21.97%|21.33%|
|fresh1|colored_noise|19.78%|20.03%|22.95%|23.95%|21.17%|19.90%|
|fresh1|severe_nuisance|22.62%|22.79%|20.21%|20.69%|24.15%|23.24%|
|fresh1|dropout_gain|19.34%|18.10%|16.61%|17.85%|20.82%|19.08%|
|fresh1|scatter_markov|20.73%|19.34%|23.91%|24.31%|19.57%|20.32%|
|fresh1|combined_stress|23.91%|19.70%|19.45%|20.78%|20.48%|21.31%|

## Reproduction

From this authoring directory on ARM64, run the following commands. The runner uses disposable, network-isolated 4 GiB containers with two CPUs. All four requested thread variables are set to two on docker run. The verifier pins numerical libraries to one thread as specified in the contract. The runner traps exits and removes the named container.

~~~sh
id=$(basename "$PWD")
docker build -t "bmebench-a-$id:r1" "../../tasks/$id/environment"
./docker.sh '/solution/solve.sh; python3 smoke.py; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace:/tests; python3 /devwork/check.py' >smoke.log
./gate.sh reference1 reference2 fresh1 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
python3 report.py
docker rmi -f "bmebench-a-$id:r1" || true
~~~

The public handoff contains the 13 public SHA-256 digests. The private evidence manifest records the submitted files, test harness, held-out verifier, control sources and final receipts. The previous B and C reports concern Round 0. Round 1 awaits independent review.
