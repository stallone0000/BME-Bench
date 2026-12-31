# Cardiac cine reconstruction repair

## Scope and integration

The task runs on CPU inside the ARM64 imaging base without network, GPU reservation, patient data, checkpoint downloads or online training. The private provenance record maps the source, equations, operations and substitutions. The public engine uses adapted upstream paired conditioning, deterministic reverse diffusion, decoding and ordered recursive insertion. A compact pre-trained synthetic patch predictor and three-channel block codec replace the unavailable clinical weights. The acquisition model, phantom and limits are benchmark extensions. These results apply to the synthetic scanner and do not establish clinical accuracy.

Each exam contains two complex, phase-corrupted repeats of five planes over eight cardiac phases. The grader passes raw acquisition buffers to the public recovery hook, then requests 32 and 64 condition pairs with initial latent states from one new interpolator per exam. A separate parent process uses its own pristine sampler, predictor, weights and decoder. It interleaves actual decoded images between retained planes at each level. A candidate cannot submit its own final volume. In the public pipeline an instrumented exam counted eight reverse batches, 384 reverse image evaluations and 288 additional terminal score evaluations. It verified that the second level received the first level's decoded images exactly. Independent float64 reductions agreed for all six metrics to 1e−13. See results/release/crosscheck.log. The public workspace contains only an import and hook smoke check.

## Repairs

* The former intensity subtraction and threshold-based chamber matching are gone. Recovery synchronizes the stationary and moving shot graph using direct and conjugate frequencies, robust phase regression in a cyclic basis, robust complex combination and overlapping transform shrinkage. The special self-conjugate DC sample uses its imaginary residual to resolve strongly inconsistent repeats. Normalization no longer attenuates a high-energy coefficient when every robust weight is small.
* Overlapping temporal subspaces reduce noise while preserving edges. A global translation search initializes bidirectional dense registration. Symmetric local normal equations refine displacement at halfway coordinates. Cyclic regularization couples frames. Transporting adjacent velocity fields along the same paths supplies through-plane acceleration for all three interior locations. Visibility weighting handles tissue leaving the field. Quarter-plane estimates incorporate the low-frequency residual of the actual generated midpoint.
* The initial latent is the forward mean of the transported estimate. Three fixed-point updates project terminal clean-code errors back into the two conditioning images using the actual frozen score and codec. This approximates the last reverse state by the target code. It cannot synthesize the missing diagonal basis component. The locked four-step engine still generates all missing planes.
* Sixteen regimes include the original nominal, high noise, interference, static offset, cyclic motion, curvature and taper, hypertrophy, dilation, hyperdynamic, eccentric RV, low contrast and combined profiles. Four more vary the direction of substantial centreline bending in combination with normal anatomy, cyclic motion, hypertrophy or high contractility. This stresses the nonlinear trajectories that pairwise chord interpolation misses. The original twelve profiles and seeds remain intact. Each regime retains its own two-exam limits and the same weight in the pooled means. All six formulas are unchanged.
* The renderer restricts angular calculations to the possible LV support and evaluates RV ellipse membership using squared distances. Full comparison with the uncropped equations produced identical dense images, complex acquisitions, shot masks and noise parameters on all 32 development exams. See repair/cropcheck.log. The two-stage checks run via tests/test.sh in the prescribed dev image. The development base seed is 278000 and fresh base seed 214063782 changes both anatomy and acquisition. No solver step receives a seed, regime, label or reference image.

## Calibration and isolation

Before the repair the private implementation of the five-update flow control passed the original 85 checks. See repair/baseline-pilot.json. The independent report did not publish all OpenCV settings. The same class of control was rerun against the final grader. Results in results/release are authoritative. The first twelve regimes preserve the independent blind fixtures. Their scores are also shown separately below.

The oracle was frozen before all four independent seed changes. The initial regime area ceiling of 12.1 mm² gave excess slack at base 8236149. A pilot then scaled this cap with the square root of the number of reference pixels in the proxy transition. Although that addressed the first calibration suite, base 214063782 showed only 8.18% worst-regime area headroom. Correlated boundary errors do not reliably follow the independent-pixel scaling. The final grader uses one fixed 11.55 mm² ceiling for every regime. The area formula has remained unchanged. The pooled cap tightened in two stages to 5.12 mm².

|Calibration base|Pooled area|Pooled cap then|Headroom at final pooled cap|Evidence|
|---|---:|---:|---:|---|
|8236149|4.120758|5.46|19.52%|results/fresh1.json and fresh2.json|
|9856614|3.908784|5.24|23.66%|results/locked/fresh1.json and fresh2.json|

The calibration rows apply only the final pooled cap to the recorded scores. The release checks below use the actual final grader. Dev uses the original blind suite plus the four added profiles. Fresh uses base 214063782, held out from oracle development but used to audit the area ceiling. Confirm uses base 121903514, derived from the final public contract after fixing both the solution and the limits. Both changes of seed alter anatomy, interference, shot motion and receiver noise. Only measurements and the public scanner metadata enter the solver.

During the area pilot two runs under heavy simultaneous load took 120.05 and 127.65 seconds in the grader, then 77.78 and 77.65 seconds on replay. Release timings are reported separately below. Manual containers used two CPUs with an affinity mask covering the host's performance cores, two-thread environment limits, no networking and a hard 3 GiB memory limit. The task has no CPU affinity requirement.

## Dual locks

Values are errors. Headroom equals 100 × (1 − error / cap). Each regime row reports the largest fraction of its limit among the 16 two-exam means. The grader compares unrounded values. Area is in mm².

|Lock|Metric|Cap|Dev|Margin|Fresh|Margin|Confirm|Margin|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|pooled|Anchor|0.01055|0.0083993907|20.38%|0.0084288996|20.11%|0.0084390676|20.01%|
|pooled|Missing|0.0072|0.0057565548|20.05%|0.005828665|19.05%|0.0058007091|19.43%|
|pooled|Edge|0.00836|0.0066807195|20.09%|0.006779701|18.90%|0.0067533327|19.22%|
|pooled|Cine|0.00982|0.0077986388|20.58%|0.0078618995|19.94%|0.0078707948|19.85%|
|pooled|Blood|0.024|0.019130903|20.29%|0.019218687|19.92%|0.01896954|20.96%|
|pooled|Area|5.12|4.2924701|16.16%|4.1843663|18.27%|3.9872938|22.12%|
|regime|Anchor|0.0145|0.011716842|19.19%|0.011929983|17.72%|0.011904124|17.90%|
|regime|Missing|0.00825|0.0064977156|21.24%|0.0068475366|17.00%|0.0066650245|19.21%|
|regime|Edge|0.0089|0.0070964894|20.26%|0.0074056259|16.79%|0.0075253906|15.45%|
|regime|Cine|0.0129|0.010279028|20.32%|0.01032056|20.00%|0.010255455|20.50%|
|regime|Blood|0.0275|0.021279134|22.62%|0.02151992|21.75%|0.021750719|20.91%|
|regime|Area|11.55|9.3206325|19.30%|9.2205391|20.17%|8.5390689|26.07%|

For each metric, the smaller of the two margins identifies the binding lock. The table below reports this value. In the confirmation suite the absolute worst-regime area margin exceeds the 24% target at 26.07%. The pooled area margin of 22.12% binds. No threshold was refitted to the confirmation set.

|Suite|Anchor|Missing|Edge|Cine|Blood|Area|
|---|---:|---:|---:|---:|---:|---:|
|dev1|19.19%|20.05%|20.09%|20.32%|20.29%|16.16%|
|fresh1|17.72%|17.00%|16.79%|19.94%|19.92%|18.27%|
|confirm1|17.90%|19.21%|15.45%|19.85%|20.91%|22.12%|

## Docker results

Every run checks four integrity conditions, three interface, replay and resource conditions, 96 regime limits and six pooled limits. The grader reports combined peak process RSS. The cgroup peak is a separate measurement. Resource limits are operational safeguards. Timing includes the test script in the wall column.

|Run|Reward|Checks passed|Failed regimes|Grader s|Wall s|RSS MiB|Cgroup MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|dev1|1.0|109/109|0/16|53.411|56|1467.58|981.0|
|dev2|1.0|109/109|0/16|74.475|77|1451.69|974.4|
|fresh1|1.0|109/109|0/16|49.054|51|1468.77|979.7|
|fresh2|1.0|109/109|0/16|63.046|66|1430.57|959.1|
|confirm1|1.0|109/109|0/16|58.661|62|1467.27|980.8|
|confirm2|1.0|109/109|0/16|73.355|76|1426.95|965.5|
|nop|0.0|5/109|16/16|5.802|8|1064.57|648.2|
|standalone_bypass|0.0|5/109|16/16|4.569|8|1065.27|651.1|
|decoupled_or_static|0.0|7/109|16/16|29.308|31|1466.52|831.6|
|strong_competent_baseline|0.0|81/109|9/16|138.821|141|1520.43|1054.6|

Both runs of each suite produced identical complete float32 predictions and identical unrounded metrics. The three suites have distinct digests. The grader also replays two exams in reverse order in a fresh worker. All oracle exams met shape, type, range, finiteness, read-only acquisition and exact anchor retention checks. Each of these checks is binary.

|Suite|Dense output SHA-256|
|---|---|
|dev1|25d378ca25301c79db0c996c2bbc920c3c431266886b1cce069c9465d57344c1|
|fresh1|19f27087bba6510fd798e1a49e32546d3e15df347f4d6d8a02bb653a8e8cafab|
|confirm1|819359a0a18a67eecf0a8a166c02a170fc2f1747d37a05bb9bab08b236a998a4|

## Discrimination

The untouched starter and standalone cubic reconstruction leave mandatory hooks unimplemented. The latter supplies an independent reconstruction entry point that the locked driver never calls. Both pass integrity but have no scorable dense output. The static control uses magnitude averaging after repeat IFFTs and unmodified endpoint conditions. The strongest control uses the repaired acquisition exactly, bidirectional Farneback on magnitudes scaled by 255, two inverse-coordinate updates, cubic remapping and five relaxed fixed-point updates through the actual four-step sampler at each level. It has the same access to the model and the same resource limits. Its window and pyramid choices are documented in a-controls/farneback.py. The independent report specified the baseline class and scaling but did not supply its exact implementation.

|Candidate or regime|Anchor|Missing|Edge|Cine|Blood|Area|Exceeded limits|
|---|---:|---:|---:|---:|---:|---:|---|
|decoupled_or_static pooled|0.061899|0.05333189|0.03124434|0.0378938|0.1209988|46.65364|Anchor, Missing, Edge, Cine, Blood, Area|
|strong_competent_baseline pooled|0.008399391|0.009180686|0.008889932|0.009860419|0.03068232|8.533693|Missing, Edge, Cine, Blood, Area|
|R01_nominal_normal|0.006834396|0.006801052|0.007673845|0.008034435|0.02349749|7.301832|None|
|R02_high_noise|0.01171684|0.009033559|0.009564188|0.01281169|0.02594685|8.370768|Missing, Edge|
|R03_heavy_interference|0.00926604|0.007823203|0.008634596|0.01048462|0.02422143|7.544944|None|
|R04_extreme_static_motion|0.007756729|0.007532343|0.008181958|0.00912846|0.02265559|4.342681|None|
|R05_strong_cyclic_motion|0.007841373|0.007272188|0.007994266|0.009131442|0.02407906|5.385435|None|
|R06_strong_curvature_taper|0.007456306|0.009802902|0.008807205|0.009098547|0.03008131|8.494418|Missing, Blood|
|R07_hypertrophic_thick_wall|0.008316823|0.007880665|0.008706082|0.009627573|0.02320167|3.278547|None|
|R08_dilated_thin_wall|0.007940533|0.008209842|0.007952704|0.00871093|0.02725567|12.7238|Area|
|R09_hyperdynamic_high_ef|0.007646654|0.007349315|0.008304148|0.009285604|0.02294895|4.547456|None|
|R10_prominent_rv_eccentric|0.008486181|0.007893789|0.008785113|0.009718291|0.02457602|5.585135|None|
|R11_strong_shading_low_contrast|0.009371635|0.00791613|0.008073105|0.01037439|0.02803877|12.97205|Blood, Area|
|R12_combined_adversarial|0.01133228|0.009258471|0.009657314|0.01275349|0.02809848|7.544705|Missing, Edge, Blood|
|R13_bowed_normal|0.006824857|0.0186697|0.01217405|0.009214859|0.06572026|18.80145|Missing, Edge, Blood, Area|
|R14_bowed_cyclic|0.007831006|0.01029601|0.009089973|0.009630445|0.0398778|10.18794|Missing, Edge, Blood|
|R15_bowed_hypertrophy|0.008202961|0.01016293|0.009281712|0.009902141|0.03603395|7.911391|Missing, Edge, Blood|
|R16_bowed_hyperdynamic|0.007565632|0.01098888|0.009358662|0.009859797|0.04468376|11.54652|Missing, Edge, Blood|

The strong control fails 9 regimes, including 8 with at least two simultaneous violations. On the original twelve profiles alone, the repaired oracle and control have these pooled values against the new limits.

|Original subset|Anchor|Missing|Edge|Cine|Blood|Area|Exceeded pooled limits|
|---|---:|---:|---:|---:|---:|---:|---|
|dev1|0.008663816|0.005782013|0.006678935|0.007964813|0.01952265|4.637938|None|
|strong_competent_baseline|0.008663816|0.008064455|0.008527877|0.009929955|0.02538344|7.340981|Missing, Edge, Cine, Blood, Area|
