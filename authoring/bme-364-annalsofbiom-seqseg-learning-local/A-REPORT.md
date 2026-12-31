# Role A engineering report

## Scope and fit

This CPU benchmark exercises an offline subset of the vascular modelling pipeline at the local probability interface. The official revision explicitly supports pre-segmented input. There is no dependency on patient data or network weights. Whole-study CPU inference in the article took 20–80 minutes. We isolate sequential 3D tracing, correction of local evidence and connected assembly, with fixed-size dual-phase observations as an engineering extension. The paper did not validate this phantom, the thresholds, or simulation outcomes. No clinical equivalence or frontier-model solve rate is claimed.

The reference follows alternative outlets on interior shells, estimates local confidence from the two phases and feeding component, retains disconnected leads and suppresses redundant acquisitions. Cross-sections with merged lumens can launch several candidates. The final reconstruction uses both overlapping probability assemblies, infers axial enhancement loss from the relative upper envelopes, attenuates late venous signal, estimates local gains and iteratively fits a regularized latent binary object under both physical point spread functions. It maps the result back to acquired blocks. This design couples exploration to partial-volume recovery. A missed view leaves no way to restore the distal surface.

## Upstream execution

The trimmed Apache-2.0 source carries modification notices and the complete license. The code in environment/assembly.py retains the upstream Gaussian grid and incremental weighted update with array storage replacing image conversions. The driver calls create_step_dict, VesselTree.add_step or add_branch, and Segmentation.add_segmentation as views arrive. The reference extends get_next_points in tracing_functions.py and Segmentation.reconstruct in assembly.py, using VesselTree.sort_potential_radius to order prospective branches. A separate evaluator uses its own installed copy of the upstream assembly to combine the submitted blocks. Only the seed component of this merge can score. The installed runner exchanges crop requests and binary arrays through pipes. No ground truth or generator enters the callbacks. This separation enforces the API for ordinary submissions. Both processes still share the same root container. The unmodified-path control adds an independent predictor and yields the same mask digest as the starter.

## Evaluation and calibration

Each of twelve regimes contains eight distinct 82 × 80 × 80 volumes. The generator sweeps variably narrowed, expanded and tapering curved lumens in physical space. Two acquisitions have phase-specific partial volume, contrast attenuation, smooth gain, shared spatial structure, correlated noise and view-edge uncertainty. Hidden profiles in order cover mild heterogeneity, thick slices, strong noise, focal stenosis, ectasia, bolus dropout, tortuous paths, narrow distal branches, venous enhancement, broad point spread, mixed distortion, and combined anisotropy with pathology. Both volume and surface tests run on the 3D geometry. Local volume is measured in 2.4 mm neighbourhoods at rounded centreline points. Boundary errors and omitted thin branches cannot be averaged away by the trunk. Nominal noise and point spread adjust the first four regime ceilings. Local volume has a common geometric budget across acquisitions.

Early calibration revealed missed branches at merged exits, then underestimation during bolus attenuation on additional seeds 816559 and 740921. Both became development data. The final correction estimates common attenuation and gives affected unresolved branches a local allowance. The larger eight-case profiles reduce dependence on any single takeoff location. A further suite at 506119 passed but exposed slack in two regime caps, which were tightened from 0.0665 and 0.073 to 0.0622 and 0.0666. No reference changes followed that suite. The unseen 890672 run then passed every lock. Its worst branch margin was 24.20%, so the final ceiling was rounded down to 0.0620. The reference, observations and scoring equations stayed fixed. Both suites and controls were rerun in the final image. The pre-rounding logs remain in calibration/rounding for comparison. Calibration logs are in calibration/. The formal test uses seed 378341 and the independent repeat uses seed 890672 with the same physical profiles and completely new random draws. The reference does not consult seed, profile, truth, or case order.

The offline ARM64 image used the required dev tag and base, two CPUs, a 3 GiB cgroup limit and all four thread limits at two. The Harbor schema loaded locally. The public smoke passed before and after installation. The manual wrapper run.sh executes each control in a fresh container with tests/test.sh and reads reward.txt. Use `./run.sh oracle` for development and `./run.sh oracle 890672 8` for the independent suite after rebuilding. The latter calls the same verifier with only generator seed and replicate count arguments.

A separate geometry check exercised seven overlapping and border-clipped blocks on a non-cubic volume. The installed merge differed from a direct float64 weighted sum by at most 2.02 × 10⁻⁷. Identical masks gave zero on all five error axes and on the directed excursion check. See results/geometry.

## Dual locks

Headroom is 100 × (1 − error / ceiling). Worst means the maximum after dividing each regime mean by its acquisition factor (one for local volume). All five metrics use upper bounds.

|Lock|Error|Ceiling|Development|Margin|Independent|Margin|
|---|---|---:|---:|---:|---:|---:|
|mean|Omission|0.034|0.0271973|20.01%|0.0274724|19.20%|
|mean|Spill|0.0266|0.0212745|20.02%|0.0215713|18.90%|
|mean|Branch omission|0.0498|0.0398112|20.06%|0.0396532|20.38%|
|mean|Surface mm|0.0955|0.0762005|20.21%|0.0769965|19.38%|
|mean|Local volume|0.049|0.0393074|19.78%|0.0389429|20.52%|
|worst|Omission|0.0408|0.0316717|22.37%|0.0337518|17.27%|
|worst|Spill|0.0294|0.0228689|22.21%|0.0239109|18.67%|
|worst|Branch omission|0.062|0.0523552|15.56%|0.0471493|23.95%|
|worst|Surface mm|0.108|0.0864619|19.94%|0.0851527|21.15%|
|worst|Local volume|0.0666|0.0560940|15.77%|0.0525704|21.07%|

## Execution

|Run|Seconds|Peak MiB|Minimum centreline capture|Maximum surface excursion mm|Reward|
|---|---:|---:|---:|---:|---:|
|Development 1|31.2|151.45|0.994152|4.308132|1.0|
|Development 2|31.87|151.84|0.994152|4.308132|1.0|
|Independent 1|30.77|152.63|0.997076|3.298485|1.0|
|Independent 2|30.97|149.59|0.997076|3.298485|1.0|

600 seconds gives 18.83× the slowest measured verification time. Peak is the container memory.peak counter. No GPU. The acquisition limit is 30 including seed and both suites use the full budget on some cases. All cases meet the discrete protocol, seed and six-connectivity requirements. Hard geometry limits are 95% centreline capture and 5.3 mm excursion.

* Development ordered binary mask SHA-256, identical in both runs, `297afdfeb0c783a89fe4c3d2a56df3b3473ee88a5fb4b97749bfdc49662956b3`
* Independent ordered binary mask SHA-256, identical in both runs, `b274be37f5fc3a4bede6343a3caa043a11596eb1e97738be023d70eb7618b291`

## Wrong controls

|Control|Omission|Spill|Branch omission|Surface mm|Local volume|Failed regimes|With ≥2 failures|Reward|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|nop|0.7750772|0.0051512|0.9739366|16.6319652|0.9370514|12|12|0.0|
|standalone_bypass|0.7750772|0.0051512|0.9739366|16.6319652|0.9370514|12|12|0.0|
|decoupled_or_static|0.0583308|0.0454909|0.2142049|0.1703757|0.1223072|12|12|0.0|
|strong_competent_baseline|0.0358150|0.0343917|0.0470020|0.1072244|0.0544676|12|6|0.0|

Strong baseline regime indices with at least two simultaneous failures are 2, 5, 8, 9, 10, 11. See results/strong_competent_baseline for every failing (regime, metric) pair in zero-based order. All control logs under results include the actual reward file value.

The nop leaves both hooks alone. The standalone control supplies a dual-phase full-volume region grower outside the required path. The static control reaches branch outlets but uses fixed contrast correction and a constant phase mix. The competent baseline prioritizes multiple shell peaks, tracks connectivity with fallback candidates and suppresses revisits. It uses Gaussian overlap fusion in both phases, adaptive peak normalization, venous suppression, anisotropic dual-channel Wiener deconvolution with frequency regularization, conservative early gating and hole filling. It meets both hard geometry invariants. Spill and surface accuracy remain limiting even when branches are reached. No baseline training, internet access or GPU is involved.

## Handoff

The public manifest covers both top-level public texts and every environment file. The task tree was scanned for author, publication, source, personal, host and mirror identifiers. There are no archives. Only a tiny straight-cylinder smoke is in the workspace. Complete paper mapping and source revision are confined to PROVENANCE.md and private authoring records.
