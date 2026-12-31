# Round 0 audit

## Scope and execution

The offline CPU workload starts at the logged trajectory boundary. This is a clinical informatics extension of study metadata linkage and process-level subgroup auditing. There is no patient data, trained driver, external judge or diagnosis claim. The source crosswalk is in PROVENANCE.md. A missing identifier and noisy second projection are engineering stresses introduced here.

Each of 12 sites generates 600 linked calibration studies and 6,400 unlinked studies with five six-option questions apiece. The 420,000 question records per suite share study-level anatomy. Ellipsoidal chord lengths approximate projected chest, lung and cardiac thickness. Dependent fluid, focal opacity, ribs, correlated scatter and readout bands alter visibility. Four local noise fields and drift in fluid prevalence, call repetition and reliability challenge the linkage. Questions have independently shuffled options. Difficulty depends on disease burden, tool exposure, group and language. The clinical traces are simulated, so these measurements cannot be interpreted as measured demographic differences in a deployed system.

The digest-checked upstream trajectory parser, final-text extraction, age binning, tool aliases, lexical patterns and START transition loop produce the actual arrays. Identical messages reuse their feature extraction. Removing the extractor breaks cohort construction. The editable analysis module must complete the metadata join and all four reports. The verifier invokes it in a fresh process for each site. It independently recomputes group statistics from submitted weights before comparing with the concealed bijection. Support smoothing and sign conventions are explicit in CONTRACT.md.

The reference estimates a correlated noise subspace using matched residuals, batch totals and centered secondary images. It estimates local variance away from anatomical modes. Regularized logistic fits on the pilot estimate response reliability and subgroup evidence from tool use and language. A sum over bijections produces marginal link weights, which enter both the numerators and denominators of the clinical contrasts. Confidence affects both omitted links and spurious mass. One uncertain link influences five answers and every tool encountered.

## Validation

The first calibration exposed small-support routing instability. Symmetric pseudocounts bound the impact of a nearly empty source. Spatial readout variation was added after testing a simpler single-noise family. The two link errors use RMS units. The earlier calibration seed 98531471 was retired before final independent validation. The final suites use 76318 and 410729353. The fresh suite changes only the generator seed.

Harbor 0.28.0 parsed the task. The evidence below comes from direct ARM64 Docker runs of tests/test.sh with the required tag, no network, no GPU, two CPUs, thread limits of two, 3 GiB memory and swap cap, and automatic removal. The measured duration covers the complete Python grader, including cohort generation and children. The peak is the container cgroup memory.peak. The SHA-256 covers all submitted tensors, in key order by site.

|Run|Reward|Seconds|600 s / time|Peak MiB|Output SHA-256|
|---|---:|---:|---:|---:|---|
|dev1|1.0|28.031|21.4×|503.1|db27ab359a64578d7d03512576b33d2172418468ae84b2449f1179d15ea0e2e9|
|dev2|1.0|28.061|21.4×|503.4|db27ab359a64578d7d03512576b33d2172418468ae84b2449f1179d15ea0e2e9|
|fresh1|1.0|21.352|28.1×|504.7|e772a172c7d1c755ba6e55499c71a7f0b0c6e150578cd20806506145d703bda3|
|fresh2|1.0|12.207|49.2×|503.7|e772a172c7d1c755ba6e55499c71a7f0b0c6e150578cd20806506145d703bda3|

Headroom is 100 × (ceiling − observed) / ceiling. The local lock uses the worst site separately on each axis. Full precision results are in evidence/.

|Lock|Axis|Ceiling|Dev|Margin|Unseen|Margin|
|---|---|---:|---:|---:|---:|---:|
|mean|True link RMS|0.41|0.3339505|18.55%|0.3315149|19.14%|
|mean|Spurious RMS|0.33|0.2679877|18.79%|0.2651684|19.65%|
|mean|Outcome|0.0377|0.0309657|17.86%|0.0302697|19.71%|
|mean|Exposure|0.0675|0.0548615|18.72%|0.0542034|19.70%|
|mean|Routing|0.043|0.0349626|18.69%|0.0344986|19.77%|
|mean|Language|0.034|0.0276459|18.69%|0.0278510|18.09%|
|max|True link RMS|0.472|0.3883572|17.72%|0.3762191|20.29%|
|max|Spurious RMS|0.365|0.2992291|18.02%|0.2905741|20.39%|
|max|Outcome|0.0436|0.0366131|16.03%|0.0345788|20.69%|
|max|Exposure|0.0785|0.0654015|16.69%|0.0615594|21.58%|
|max|Routing|0.054|0.0453518|16.02%|0.0420158|22.19%|
|max|Language|0.0417|0.0341083|18.21%|0.0341657|18.07%|

All four runs passed the discrete gates on 12/12 sites. These include extractor integrity, both module calls, exact dictionary and tensor shapes, float64, finiteness, probability bounds, row and column conservation and report consistency. Discrete gates have no percentage margin. check_math.py independently enumerates small bijections, checks age 59/60, repeated calls, lexical exclusions, zero support, signs and rejection of five malformed outputs.

## Controls

|Control|Reward|Result|
|---|---:|---|
|nop|0.0|Untouched link entry point raised NotImplementedError.|
|standalone_bypass|0.0|A separate complete solver passed its smoke test. The required module was unchanged and raised NotImplementedError.|
|decoupled_or_static|0.0|Centered cosine similarity with global linear assignment and the full audit. All sites evaluated.|
|strong_competent_baseline|0.0|All sites evaluated. 10 exceeded at least two local limits.|

The strong control fits residual covariance on linked studies. Three regularizations contribute distance and normalized correlation features. Regularized logistic models estimate response accuracy and subgroup evidence. Three-fold out-of-sample pilot predictions train a joint score by likelihood optimization. A validation sweep selects temperature for balanced soft assignment. Both numerical controls share the full reference audit, isolating inference quality.

|Control and statistic|True link RMS|Spurious RMS|Outcome|Exposure|Routing|Language|
|---|---:|---:|---:|---:|---:|---:|
|decoupled_or_static mean|0.8140438|0.8140438|0.0928594|0.1860273|0.1348516|0.0885052|
|decoupled_or_static max|0.8557709|0.8557709|0.0977500|0.1998972|0.1446094|0.0933750|
|strong_competent_baseline mean|0.4756890|0.3449328|0.0468293|0.0868445|0.0595334|0.0455282|
|strong_competent_baseline max|0.5388563|0.3753539|0.0517189|0.0949121|0.0699415|0.0508438|

|Site (zero based)|Strong baseline local failures|
|---:|---|
|0|True link RMS, Outcome, Exposure, Routing, Language|
|1|True link RMS, Spurious RMS, Outcome, Exposure, Routing, Language|
|2|None|
|3|True link RMS, Outcome, Exposure, Routing, Language|
|4|Exposure|
|5|Outcome, Exposure, Routing, Language|
|6|Outcome, Exposure, Routing, Language|
|7|True link RMS, Outcome, Exposure, Routing, Language|
|8|True link RMS, Outcome, Exposure, Routing, Language|
|9|Exposure, Routing, Language|
|10|True link RMS, Outcome, Exposure, Routing, Language|
|11|True link RMS, Outcome, Exposure, Routing, Language|

Reproduce with bash build.sh, then bash verify.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline from this directory. Full output is retained in evidence/. A frontier-agent trial was not run. The discrimination evidence is mechanical.
