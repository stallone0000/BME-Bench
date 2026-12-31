# Role A validation

## Scope

The seed passes the strong-fit gate at the material-point level. The upstream solver participates in the paper. Full distributed FE assembly requires libraries absent from this ARM64 base. A prescribed affine motion makes the continuum constitutive subproblem directly measurable. The benchmark uses two bonded myocardial plies, a transmural normal, fiber and sheet tension switches, viscous Green strain rate and delayed contractile kinetics. Thickness weighting mixes the two responses before sensor corruption. This is an inverse extension under imposed deformation. It does not simulate the chambers, determine pressure or claim clinical validation.

The private source map is in PROVENANCE.md. MIT notices travel in tests/NOTICE. Only the two edited modules enter the verifier worker. The verifier imports the hash-pinned kernel prefixes in its own process. It calls the upstream kinematics and material operators to synthesize the measured response, to check every submitted transfer stress against the submitted parameters and to produce the independent clean target. Symmetric complex perturbations differentiate the actual energy. Thus the forward check and the oracle use different derivatives. Activation updates follow the retained upstream scalar step. The probe in runs/probe checks a zero-strain preactivation state, determinant, trace of volumetric rate, parameter endpoints, stress and nine sensitivity columns.

Each suite contains 12 batches of 160 independent samples. There are 384,000 measured material frames and 307,200 unseen transfer frames per suite. Regime indices below are zero based.

|Index|Principal challenge|
|---|---|
|0|Mixed contraction with moderate zero shifts|
|1|Tripled stiffness and high contractility|
|2|Stiff material, weaker activation, steep fiber angles|
|3|Compliant layers under strong contraction|
|4|Shallow angles, broad asynchrony and missing samples|
|5|Close timings and frequent zero changes|
|6|Gross errors and gaps near relaxation|
|7|Steep angles and scattered dropout|
|8|Compliant weak contraction and spikes|
|9|Shallow stiff layers with close delays|
|10|Elevated zero wander, moderate activation|
|11|Broad delays, wandering offsets, relaxation dropout and resets|

## Identification

The solution differentiates the entire switched energy, including the dependence on fiber rotation. It propagates tension and shifted copies for time sensitivities. A bounded joint fit eliminates per-channel affine nuisance terms, models innovations over valid observation intervals, checks competing assignments of contraction timing and refines with local estimates of noise intensity. These mechanisms separate offsets from viscosity, constrain angle and contractility jointly and keep the two timing histories distinguishable during dropout. The separate motion tests the fitted constitutive behavior away from the observed path.

## Calibration and reproducibility

Development used seed 332567. A preliminary check on 79311117 passed with a 14.90% pooled stiffness margin and narrow extreme-case margins. That check became calibration data. Limits were adjusted before the independent run below. On successful held-out verification the worst angle ceiling alone was tightened from 0.313 to 0.304 degrees (1.24 times the development maximum, rounded). This reduced excess headroom. No algorithm, fixture or pooled limit changed after opening the held-out suite. No test coupon parameters are passed to identification. Both suites redraw all tissue, motion and interference using the same regime families. The held-out test is a seed generalization check, not evidence about new types of instrumentation.

|Run|Seed|Seconds|Peak MiB|600 s / time|Maximum replay error (kPa)|Reward|
|---|---:|---:|---:|---:|---:|---:|
|devA|332567|70.416|125.13|8.52×|1.705e-13|1.0|
|devB|332567|44.581|125.12|13.46×|1.705e-13|1.0|
|freshC|605989501|49.067|124.61|12.23×|1.492e-13|1.0|
|freshD|605989501|52.146|124.80|11.51×|1.492e-13|1.0|

The two runs of each suite have identical numerical records, including per-regime values and maximum replay error. Time and cgroup peak memory are operational observations. CPU only, network disabled, 3 GiB cgroup, two CPUs, all four thread variables at two. See trial.sh and gate.sh. The installed Harbor 0.28.0 Task loader accepted the task and resolved both timeouts (runs/schema). Direct Docker checks executed tests/test.sh. The independent run invokes the same verifier with a separate seed.

Headroom is 100 × (1 − error / limit). Worst means the largest of 12 within-regime means on that axis. Every pooled and worst value is independently required.

|Lock|Error|Limit|Dev|Margin|Unseen|Margin|
|---|---|---:|---:|---:|---:|---:|
|pooled|θ (°)|0.214|0.1700041|20.56%|0.1687323|21.15%|
|pooled|log stiffness|0.0149|0.01172347|21.32%|0.01224956|17.79%|
|pooled|σ (kPa)|0.9|0.7259923|19.33%|0.7257494|19.36%|
|pooled|delay (ms)|0.157|0.1238775|21.10%|0.1248085|20.50%|
|pooled|η (Pa s)|8.04|6.489514|19.28%|6.404599|20.34%|
|pooled|transfer (kPa)|0.144|0.115579|19.74%|0.1131174|21.45%|
|worst|θ (°)|0.304|0.2451093|19.37%|0.2325849|23.49%|
|worst|log stiffness|0.02638|0.0200885|23.85%|0.02235867|15.24%|
|worst|σ (kPa)|1.133|0.9120891|19.50%|0.8970692|20.82%|
|worst|delay (ms)|0.227|0.1761489|22.40%|0.1864497|17.86%|
|worst|η (Pa s)|9.78|7.595162|22.34%|8.201429|16.14%|
|worst|transfer (kPa)|0.174|0.1383727|20.48%|0.1458067|16.20%|

Hard checks are categorical. Both suites passed 12/12 source and output interfaces, 1,920/1,920 physical parameter rows within bounds, and 921,600/921,600 stress entries within 1e-6 kPa. The replay tolerance checks numerical identity and is separate from the six accuracy limits.

## Controls

|Control|Reward|Failure|Seconds|
|---|---:|---|---:|
|nop|0.0|Constitutive replay in first batch|0.981|
|standalone_bypass|0.0|Constitutive replay in first batch|1.105|
|decoupled_or_static|0.0|6/6 pooled, 12/12 regimes, 12/12 on multiple axes|32.067|
|strong_competent_baseline|0.0|6/6 pooled, 9/12 regimes, 8/12 on multiple axes|67.043|

The standalone control runs the complete estimator in a separate package on an independent sample and leaves both graded modules untouched. The single-stage control fits all parameters with a robust affine zero model but no dynamic drift estimator. The strong control shares the full nonlinear stress, sensitivities, constrained joint fit, two delay assignments and gap-aware robust innovations with the oracle. It further estimates a robust scale per coupon and channel and refits using Cauchy weights. It lacks time-local noise tracking. Both numerical controls passed physical replay. No deliberate output damage or timeout is used.

|Run|θ (°) | log stiffness | σ (kPa) | delay (ms) | η (Pa s) | transfer (kPa)|
|---|---:|---:|---:|---:|---:|---:|
|decoupled_or_static pooled|4.12286 | 0.236502 | 11.31554 | 3.755387 | 67.75007 | 1.895435|
|strong_competent_baseline pooled|0.2497142 | 0.0178422 | 0.9795932 | 0.1733642 | 10.1806 | 0.1585821|
|Strong 0|0.2261136 | 0.01704164 | 0.6870157 | 0.1270331 | 7.649793 | 0.116707|
|Strong 1|0.1387903 | 0.009668195 | 1.027779 | 0.116975 | 11.43798 | 0.1759318|
|Strong 2|0.1308833 | 0.006421417 | 0.7456719 | 0.1761844 | 9.508469 | 0.1205476|
|Strong 3|0.2496824 | 0.02892404 | 0.8282824 | 0.099181 | 7.36645 | 0.1267204|
|Strong 4|0.273567 | 0.01736486 | 1.031573 | 0.2420068 | 12.00425 | 0.165|
|Strong 5|0.3632308 | 0.02433404 | 1.082773 | 0.1936777 | 11.47431 | 0.1713937|
|Strong 6|0.1989574 | 0.0129999 | 1.033353 | 0.1987422 | 11.43527 | 0.1791538|
|Strong 7|0.2829515 | 0.01967127 | 1.158579 | 0.1364461 | 10.96796 | 0.1762922|
|Strong 8|0.3774781 | 0.0243104 | 0.9856078 | 0.1873026 | 10.27538 | 0.1641499|
|Strong 9|0.1513849 | 0.009773023 | 0.8824434 | 0.1322103 | 9.509823 | 0.1378484|
|Strong 10|0.2920163 | 0.02050409 | 1.148008 | 0.2443451 | 10.6331 | 0.1833901|
|Strong 11|0.3115154 | 0.0230935 | 1.144033 | 0.2262668 | 9.90445 | 0.1858506|

Raw numerical records are in runs/*.log. The strong control is a mechanical difficulty check. No external frontier agent trial has been performed.
