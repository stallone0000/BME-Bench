# Role A engineering report

The task extends the source solver's distance stage for a deterministic pooled single-cell imaging assay. See PROVENANCE.md for the paper and exact source correspondence. The reference reconstructs a 48-dimensional phenotype at nine doses for 230,400 representative cells across 36 plates. Each plate has its own frozen dual witness. The 12 regimes vary marker polarity, optical blur, exposure overlap, count depth, response strength, cooperativity, half-response and phenotype texture. Each has three independently seeded plates. All data are phantoms. The suite uses no patient records, external weights or downloaded assay data.

The retained linear orthogonalization, activation and neural network run both in the prediction process and in trusted verification. Geometry.field preserves the upstream autograd direction and Geometry.transport applies the source displacement operator. Both the control rank and the clean detector probabilities depend on this model. The verifier reconstructs the actual marker tensor from distances and re-evaluates the neural detector on it. Only the edited upstream distance module is staged with the byte-checked frozen path. An external optimizer is ignored. Verification uses a separate process with numeric files, a fixed CPU budget and no GPU. The Docker main process remains root.

The solver estimates gate response from mixed detector means, then jointly fits smooth log-amplitude, log-midpoint and log-cooperativity fields. It treats each well as a mixture and integrates both noisy detector laws. Analytic histogram derivatives, damped Fisher updates, coarse-to-fine frequency regularization and order projection couple the inverse problem. A fit that blurs neighboring responses can improve noise tolerance but loses local change. Matching individual noisy bins can spoil saturation, interpolation and clean distribution fidelity. No stochastic training is involved.

## Verification

Run check.sh with the variant names below after building the specified task development image. Each invocation uses --rm, two CPUs, the four thread limits set to two, no network, and a hard 3 GiB cgroup limit without swap. The frozen development roots are 42516–42518. The independent stress roots are 80419527–80419529. Each root is combined with the zero-based regime index. The stress copy differs only in the root seed. Earlier pilot runs exposed a narrow local margin on single replicates, prompting a coarse-to-fine fit and replicate averaging before the final fresh suite. Raw logs are adjacent. The two runs of each suite agree exactly on all 60 regime results and both aggregate vectors.

|Run|Reward|Verifier seconds|Peak MiB|600 s factor|
|---|---:|---:|---:|---:|
|dev1|1.0|39.209|1157.7|15.3×|
|dev2|1.0|42.067|1155.6|14.3×|
|stress1|1.0|34.608|1152.1|17.3×|
|stress2|1.0|36.721|1166.4|16.3×|
|nop|0.0|7.508|1067.3|79.9×|
|standalone_bypass|0.0|10.536|1045.5|56.9×|
|decoupled_or_static|0.0|11.592|1098.2|51.8×|
|strong_competent_baseline|0.0|29.357|1195.5|20.4×|

## Continuous locks

Errors are lower-is-better. Headroom is 100 × (limit − observed) / limit. The worst column group uses the maximum over the 12 regimes, separately for each metric.

|Lock|Metric|Limit|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
|Pooled|Cell|0.01625|0.01329704|18.17%|0.01329784|18.17%|
|Pooled|Mean|0.00546|0.00447417|18.06%|0.00445908|18.33%|
|Pooled|Local|0.00392|0.00320215|18.31%|0.00322062|17.84%|
|Pooled|Dose|0.00968|0.00790783|18.31%|0.00787835|18.61%|
|Pooled|Detector|0.00448|0.00366026|18.30%|0.00366702|18.15%|
|Worst|Cell|0.02000|0.01633267|18.34%|0.01580620|20.97%|
|Worst|Mean|0.00620|0.00504974|18.55%|0.00510330|17.69%|
|Worst|Local|0.00478|0.00386827|19.07%|0.00386608|19.12%|
|Worst|Dose|0.01327|0.01086168|18.15%|0.01035782|21.95%|
|Worst|Detector|0.00512|0.00416322|18.69%|0.00422505|17.48%|

Each oracle run passed 36/36 schema and finite-value checks and all range, positivity, order and dose checks, with zero violations permitted. Discrete checks have no percentage slack. A separate audit (a-controls/audit.py, audit.log) on one replicate of each regime in both suites confirmed zero error for the true field and rejected nonfinite, negative, dose-reversed, wrong shape, wrong dtype, over-range and rank-reversing fields. Direct marker and analytic detector checks bounded mass, score and unit-gradient discrepancies by 1.1e-15, 1.3e-14 and 6.7e-16 respectively.

## Negative controls

The unchanged starter returns zero. The standalone bypass installs the full alternative solver as a separate program while leaving the integrated module unchanged. The static solver estimates gate means, projects to monotone doses and interpolates. The strong control uses the exact neural geometry, both detector likelihoods, a gate-level dose search, full exposure mixing, a 35-coefficient spatial fit with correlated dose regularization and analytic damped updates, followed by per-cell nonlinear Hill fitting and order constraints. Its flexible exposure fit is only reconciled with pharmacodynamics after the inversion.

|Control|Cell|Mean|Local|Dose|Detector|Regimes failing ≥1 / ≥2|Reward|
|---|---:|---:|---:|---:|---:|---:|---:|
|nop|1.054745391|0.707697154|0.022862277|0.219496619|0.350552561|12 / 12|0.0|
|standalone_bypass|1.054745391|0.707697154|0.022862277|0.219496619|0.350552561|12 / 12|0.0|
|decoupled_or_static|0.282577687|0.153223344|0.022862277|0.117955435|0.113714567|12 / 12|0.0|
|strong_competent_baseline|0.018388812|0.005871700|0.004604094|0.011253860|0.005520384|9 / 5|0.0|

Strong control by regime, with failed local ceilings.

|Regime|Cell|Mean|Local|Dose|Detector|Misses|
|---|---:|---:|---:|---:|---:|---|
|0|0.014786741|0.005109486|0.003723441|0.008396288|0.005570606|Detector|
|1|0.019610456|0.005854073|0.005243940|0.011103185|0.004758042|Local|
|2|0.019343047|0.005905477|0.004742403|0.011638408|0.005494168|Detector|
|3|0.017798258|0.005808811|0.004345851|0.010213660|0.005504122|Detector|
|4|0.020702694|0.006669138|0.005170040|0.011617584|0.007171308|Cell, Mean, Local, Detector|
|5|0.017590161|0.006191167|0.004341714|0.011115235|0.004604629|None|
|6|0.018010740|0.006620035|0.004206318|0.013497580|0.005828040|Mean, Dose, Detector|
|7|0.013936226|0.004320057|0.003627835|0.007098080|0.004572870|None|
|8|0.017135014|0.006389217|0.004375309|0.010455036|0.005702188|Mean, Detector|
|9|0.017478070|0.005365229|0.004588408|0.010084004|0.004822545|None|
|10|0.019786200|0.005038982|0.004905222|0.011962461|0.006316844|Local, Detector|
|11|0.022725008|0.006665852|0.005562406|0.015526212|0.005325601|Cell, Mean, Local, Dose, Detector|

The strong-baseline count in A-STATUS uses only regimes failing at least two ceilings. No live frontier-model trial was performed. These are mechanical controls.
