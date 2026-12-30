# Role A verification for Round 2

## What changed

The participant attends to one of two recurring stimuli in overlapping rapid visual EEG. A controller now changes display phase with a probability that depends on both the old and the new ordered slot pairs. A phase error reverses every visual drive in a run, including the drives that update adaptation. The attention ERP retains its sign. Each group has four persistent electrical interference coefficients. They affect the EEG through command-locked pickup waveforms and the optical reference through a different calibrated mixing matrix. This allows the same interference to corrupt the cue used to identify contrast orientation and the recording used to decode the image.

The reference phase starts positive. Subsequent epochs have 60 possible pair and phase combinations, giving up to 30 × 60⁵ histories. For six runs, the old model had 30⁶ histories and two shared eight-dimensional codes. The new likelihood has twenty shared continuous coordinates. Command polarity, lead loss, heterogeneous gain, stationary colored sensor noise, within-run adaptation, 29 nuisance modes and the full overlap of six one-second responses all affect the same inference.

The generator yields an owning copy after four runs, before drawing the remaining EEG and monitor measurements. The verifier retains both returned arrays by value before resuming acquisition. It checks exact schedule support to the stated tolerance, consistent two-step forecasts, determinism and invariance to a change of monitor sign convention. The image risks depend on the final conditional codes and initial-slot weights. A numerical win requires every pooled and per-regime limit. The four regime columns distinguish heavy lead loss, restricted schedules, low scatter and standard acquisitions using only observed calibration. The mean of the six applicable individual ceilings exceeds the pooled limit on every axis. A difficult regime can fail even if the average passes.

## Upstream scope

The frozen 200 Hz epoch conventions, visual conditioning, level mask, two attention blocks, 17-entry codebook and four-scale residual readout retain the original task's source grounding. The source audit re-extracts the model files and compares the frozen bytes and numeric parameters to the archive. Every reconstruction chunk passes through monitored blocks and quantization, and every submitted map is checked against the masked forward definition. A changed head must change the maps. See PROVENANCE.md for the source and training record. The reduced stimulus screens, acquisition electronics, EEG phantom and grading limits are benchmark simulations. No patient recordings, clinical safety limits or hardware performance claims enter this task.

## Reference and cross-check

The oracle whitens live leads and the stationary innovation sequence, then integrates the independent visual drives and per-run nuisance terms under a reference Gaussian. An attention shift affects both reference evidence and inferred drives. For each pair and phase, a density ratio replaces the two relevant drives with the recurrent codes. The EEG and optical likelihoods share the same four interference variables. For proposal ranking the reference estimates pickup from all available epochs, accounts for uncertain cue locations and uses all two-run interactions for both relative phases. A beam retains 96 histories. The final Cholesky calculation integrates all twenty dimensions jointly on each retained path. The bounded list and a 4% tail reserve on reachable events are approximations. The oracle uses no fixture-specific parameters.

The separate dense covariance check in dev/check.py propagates unit impulses on a live lead across two epochs and adds the optical observations. It compares conditional target means and centered log likelihoods for both phases. It also checks the phase transition law, owned input arrays, the zero future slices and prefix identity. See smoke.log for errors against the 1e−7 tolerance and the one public shape check. This independent check covers the continuous likelihood on given paths. It does not certify the search approximation.

## Calibration and validation boundary

The equipment and scheduling calibration is fixed per profile. The six stressors are fast overlapping flashes, severe nuisance with rotating lead loss, a vivid foil, high temporal correlation with asymmetric gain, sparse scheduling with adaptation, and combined stress at the largest batch. The first five have 1,280 groups each. The sixth has 2,560. Each suite draws 8,960 independent groups, 53,760 EEG runs and 53,760 optical samples. Rendering produces 215,040 cumulative maps. The second deadline reuses the prefix exactly.

The preliminary measurements under dev/preliminary/ include the inherited ceilings. The adjacent-pair baseline passed those old limits. Attention norms were balanced across the equipment profiles, and calibration used 818231 and 9235741 for independent draws. The streaming generator uses separate noise streams for EEG and optical measurements. A first additional cohort, 195941873861735, passed with one log-loss margin of 14.80% and one of 27.61%. That cohort now belongs to calibration, with the provisional limits and receipts preserved under dev/first_gate/. The final limits distinguish low scatter and account for log-loss variation. Pooled limits did not change between those two gates. No trial, path, image or participant was selected on the basis of its error.

The final development draw uses 818231. The fresh draw uses 244544861134529, generated after freezing the limits. The only verifier difference is DRAW_SEED. It changes all group-level image codes, interference amplitudes, schedules, phase draws, flash drives, optical noise, nuisance coefficients and background innovations. It does not change equipment calibration. The final implementation packs interaction operands by state and evaluates beam expansions in blocks of 64 groups to reduce transient memory. Both deadlines reproduced the earlier unblocked computation on a 193-group check.

## Control design

* **r1_winner** installs the original winning inverse and renderer with no adapter. The private script check.py rebuilds both from the archived starter and 17 recorded source-edit calls. A Docker replay with the archived Round 1 tests scored 1.0 on 93/93 checks. All 42 individual and pooled numerical results agree exactly with the historical Harbor receipt. On Round 2 the same two files still yield valid arrays and maps in every regime. All 42 numerical checks fail independently of the extra controller convention probe.
* **strong_competent_baseline** estimates common interference from all available runs with cue correction. It retains every ordered pair and phase, both relative-phase Gaussian interactions, the exact phase-dependent scheduler, full forward-backward smoothing and a joint 20-dimensional information filter with separate run-zero conditioning. It models repetition evidence between adjacent epochs. The full path calculation also exploits recurrence between distant epochs. Its likelihood.py preserves the original pre-blocking implementation used for the control run.
* **decoupled_or_static** first estimates pickup and commits to the corrected diode sign separately from recurrence. It respects forced phase transitions. It retains the full joint beam and the optical and EEG integrals for that phase path.
* **standalone_bypass** uses the reference inference and independent contrast screen with multiresolution interpolation. The mandatory backbone and quantizer checks reject this renderer.
* **nop** retains both starter stubs.

The controls and receipts stay in authoring. The public starter has just one uncalibrated smoke fixture. The verifier stages only frozen modules and the two submitted files, checks input integrity, verifies the frozen prefix, monitors model state and checks the complete score and resource contract. The private test runner checks functional compliance. It assumes submissions respect the prohibition on accessing the harness.

## Oracle margins

Margin is 100 × (1 − measured / ceiling). Each worst row uses the regime with the smallest margin for that metric. All 42 measured values agree at full precision across each pair of runs.

|Lock|Axis|Dev error / limit|Margin|Fresh error / limit|Margin|
|---|---|---:|---:|---:|---:|
|pooled|initial_coordinates|0.561487 / 0.690|18.63%|0.557916 / 0.690|19.14%|
|pooled|final_coordinates|0.394855 / 0.485|18.59%|0.394615 / 0.485|18.64%|
|pooled|root_brier|0.388301 / 0.478|18.77%|0.390516 / 0.478|18.30%|
|pooled|event_log_loss|0.315346 / 0.389|18.93%|0.317671 / 0.389|18.34%|
|pooled|contrast|0.250020 / 0.308|18.82%|0.250814 / 0.308|18.57%|
|pooled|localized_contrast|0.285132 / 0.349|18.30%|0.285584 / 0.349|18.17%|
|worst|initial_coordinates|0.566876 / 0.697|18.67%|0.570499 / 0.701|18.62%|
|worst|final_coordinates|0.399415 / 0.492|18.82%|0.406129 / 0.497|18.28%|
|worst|root_brier|0.383496 / 0.476|19.43%|0.388989 / 0.483|19.46%|
|worst|event_log_loss|0.309669 / 0.381|18.72%|0.313418 / 0.392|20.05%|
|worst|contrast|0.253831 / 0.314|19.16%|0.260750 / 0.314|16.96%|
|worst|localized_contrast|0.293361 / 0.358|18.06%|0.297945 / 0.358|16.78%|

The 24 binding margins span 16.78% to 20.05%. The 72 individual margins span 16.78% to 24.43%.

## Docker receipts

|Run|Reward|Checks passed|Wall seconds|600 s / wall|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|
|reference1|1.0|104/104|96.599|6.21×|1591.53|
|reference2|1.0|104/104|79.024|7.59×|1595.53|
|fresh1|1.0|104/104|105.770|5.67×|1605.73|
|fresh2|1.0|104/104|85.203|7.04×|1599.33|
|r1_winner|0.0|60/104|300.799|1.99×|1862.02|
|strong_competent_baseline|0.0|86/104|101.056|5.94×|2157.87|
|decoupled_or_static|0.0|62/104|92.664|6.48×|1597.61|
|standalone_bypass|0.0|48/104|56.882|10.55×|1583.84|
|nop|0.0|12/86|12.638|47.47×|1413.91|

Wall time covers the entire test shell including interpreter startup. Each receipt in runs/ contains the reward, elapsed nanoseconds, cgroup peak and complete verifier JSON. Invalid outputs prevent downstream scoring. Only the first three controls yield quantitative metrics.

## Pooled control errors

|Control|initial_coordinates|final_coordinates|root_brier|event_log_loss|contrast|localized_contrast|Regimes failed|
|---|---:|---:|---:|---:|---:|---:|---:|
|r1_winner|1.210376|1.256610|0.937666|3.512879|0.738370|0.661285|6/6|
|strong_competent_baseline|0.620112|0.490445|0.480257|0.450805|0.303670|0.362774|6/6|
|decoupled_or_static|0.797217|0.718161|0.697673|1.140345|0.439895|0.430023|6/6|

### Adjacent-run baseline by regime

|Family|initial_coordinates|final_coordinates|root_brier|event_log_loss|contrast|localized_contrast|Missed ceilings|
|---|---:|---:|---:|---:|---:|---:|---|
|regime_0_short_isi_adapt|0.605821|0.478147|0.488952|0.460358|0.297554|0.377374|event_log_loss, localized_contrast|
|regime_1_heavy_nuis_dropout|0.646339|0.518121|0.472849|0.431642|0.318702|0.378581|event_log_loss|
|regime_2_vivid_foil_swap|0.609444|0.481262|0.469594|0.437687|0.299185|0.354284|event_log_loss, localized_contrast|
|regime_3_high_ar1_asym|0.604804|0.474395|0.468748|0.433850|0.298647|0.358113|event_log_loss, localized_contrast|
|regime_4_sparse_high_adapt|0.631003|0.497339|0.510998|0.508874|0.305397|0.349022|final_coordinates, root_brier, event_log_loss, contrast, localized_contrast|
|regime_5_large_multistress|0.623263|0.493404|0.470398|0.432419|0.302535|0.359268|event_log_loss, localized_contrast|

## Individual regime margins

|Suite|Family|initial_coordinates|final_coordinates|root_brier|event_log_loss|contrast|localized_contrast|
|---|---|---:|---:|---:|---:|---:|---:|
|reference1|regime_0_short_isi_adapt|22.92%|21.97%|19.70%|20.22%|21.72%|18.44%|
|reference1|regime_1_heavy_nuis_dropout|20.17%|21.44%|23.20%|24.43%|21.17%|21.92%|
|reference1|regime_2_vivid_foil_swap|18.67%|18.82%|19.43%|18.72%|19.39%|18.37%|
|reference1|regime_3_high_ar1_asym|21.49%|20.47%|22.34%|23.52%|19.16%|18.06%|
|reference1|regime_4_sparse_high_adapt|20.75%|22.66%|20.35%|21.78%|21.98%|21.78%|
|reference1|regime_5_large_multistress|19.73%|19.88%|23.03%|23.99%|19.87%|19.50%|
|fresh1|regime_0_short_isi_adapt|23.64%|21.21%|21.41%|23.98%|22.06%|17.44%|
|fresh1|regime_1_heavy_nuis_dropout|23.10%|24.41%|21.63%|21.32%|24.30%|21.41%|
|fresh1|regime_2_vivid_foil_swap|19.85%|19.96%|21.24%|21.23%|20.14%|21.40%|
|fresh1|regime_3_high_ar1_asym|20.32%|19.45%|20.06%|20.34%|16.96%|16.78%|
|fresh1|regime_4_sparse_high_adapt|21.08%|21.98%|19.46%|20.05%|20.43%|21.83%|
|fresh1|regime_5_large_multistress|18.62%|18.28%|21.67%|22.57%|17.59%|18.60%|

## Reproduction

From this authoring directory on ARM64, run the following commands. The runner uses disposable, network-isolated 4 GiB containers with two CPUs. All four requested thread variables are set to two on docker run. The verifier pins numerical libraries to one thread as specified in the contract. The runner traps exits and removes the named container.

~~~sh
id=$(basename "$PWD")
docker build -t "bmebench-a-$id:r2" "../../tasks/$id/environment"
./docker.sh '/solution/solve.sh; python3 smoke.py; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace:/tests; python3 /devwork/compare.py; python3 /devwork/check.py' >smoke.log
./dev/replay.sh
./gate.sh reference1 reference2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
python3 report.py
docker rmi -f "bmebench-a-$id:r2" || true
~~~

The public handoff contains the 13 public SHA-256 digests. The private evidence manifest records the submitted files, test harness, held-out verifier, control sources and final receipts. The previous B and C reports concern Round 1. Round 2 awaits independent review.
