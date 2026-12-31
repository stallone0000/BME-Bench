# Role A verification record

## Scope and integration

The seed fits at the frozen embedding boundary. The upstream checkout contains a substantive multimodal survival graph and a separable feature stack. No patient cohort, foundation checkpoint, training loop, GPU runtime or network fetch is needed. This synthetic transfer and reconstruction benchmark makes no claim of clinical validation or reproduction of the paper's trained metrics. See PROVENANCE.md for source attribution, code locations and adaptations.

The base image has PyTorch but lacks PyG. The native CPU backend handles each patient as a disjoint masked row. The source-derived model retains separate leaf projections, relation dictionaries, patch pooling, master initialization, next and skip edges, temporal self edges, layer normalization, activation, residual and the hazard head. Single-neighbor attention has unit weight. Image relations apply temperature-scaled attention to two real tensor messages. Each site runs the same frozen model over clean and reconstructed features. No predicted logit or survival output from a separate program is accepted. The verifier checks both the frozen prefix and backend by SHA-256, executes only the site methods for estimates in a worker and recomputes every scored graph state and curve in its own process.

### Private graph intervention check

Run check_graph after build. This compares batched and individual inference, perturbs padded inputs, perturbs each live stream, tests directed step influence and replaces patch attention by nearly uniform weights.

~~~
Interface OK
unavailable leaves have zero influence
single vs batch within tolerance
leaf 0 steps [333.04614   71.66488   47.903572] max score change 1.1358862
leaf 1 steps [  0.      170.85449  35.27795] max score change 0.5336298
leaf 2 steps [ 0.       67.99524  13.543167] max score change 0.3861646
leaf 3 steps [  0.        0.      142.36426] max score change 0.4924383
leaf 4 steps [ 0.        0.       55.850166] max score change 0.25460196
leaf 5 steps [ 0.        0.       47.498173] max score change 0.29252386
attention vs uniform 0.22510096
~~~

## Statistical challenge

Each of twelve sites supplies 1,024 complete paired measurements, 8,192 retrospective and 8,192 transfer patients. Disease and step factors induce correlated clinical, blood, pathology and slide measurements. Nodal burden influences optional availability. Sites vary in case mix, slide and laboratory coverage, protocol coupling, measurement error, quality separation, adoption drift, hazard shape and follow-up loss. Three overlapping, unlabeled encoder versions may coexist within a pathway. Simulated death and censoring are sampled separately with the tie assigned to death. Clean survival is scored directly to avoid fresh event noise.

The reference separates multivariate paired regressions with deterministic fallback starts. It uses the empirical joint protocol distribution, frame volume corrections, quality evidence and a covariance model restricted to available streams to integrate joint version uncertainty. It shrinks the resulting canonical features and fits the local conditional hazards by a penalized censored likelihood with curvature penalties. This trades off averaging ambiguous versions, preserving extremes through nonlinear temporal propagation, early versus late reliability and stable ordering. A two-version pilot gave insufficient separation from coordinate descent. The final suite adds a third encoder generation and the control was upgraded accordingly.

### Threshold history

The first three-version reference run exposed a local minimum at one site, prompting residual-triggered regression restarts for both reference and strong baseline. A subsequent independent pilot (2026123101) passed but late and ordering site margins were 13.81% and 12.60%. Two site ceilings were therefore recalibrated from .0485 and .0477 to .0500 and .0497. The original measurements .04180050 and .04169162 clear those final caps by 16.40% and 16.11%. No pooled cap or estimator changed. That seed is now part of calibration. Pilot logs are historical and some used provisional limits. The stress pair S predates that adjustment and a writable buffer copy added to avoid a PyTorch read-only array warning. Its margins below are recomputed from the unchanged measurements. D, B and all five controls run on the final build.

## Locked verifier

The five lower-is-better mean limits apply to arithmetic averages of the twelve site errors. Independent worst limits apply to every site. Headroom is 100 × (limit − measured) / limit, computed before display rounding. D uses development seed 239014. S uses stress seed 8623761 used for limit checks. B uses independent seed 51693721 reserved until the artifacts and limits were fixed. Each seed redraws every site, protocol frame, patient, censor and endpoint while retaining the site designs.

|Lock|Axis|Cap|D value|D margin|S value|S margin|B value|B margin|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|pooled|Center|0.167|0.13670674|18.14%|0.13674979|18.11%|0.13669674|18.15%|
|pooled|Pathway|0.222|0.18174202|18.13%|0.18143294|18.27%|0.18180152|18.11%|
|pooled|Early|0.0248|0.02020404|18.53%|0.02011753|18.88%|0.01996034|19.51%|
|pooled|Late|0.0405|0.03302082|18.47%|0.03270592|19.24%|0.03255220|19.62%|
|pooled|Ordering|0.0417|0.03420994|17.96%|0.03366577|19.27%|0.03362437|19.37%|
|worst|Center|0.188|0.15334802|18.43%|0.15278803|18.73%|0.15377649|18.20%|
|worst|Pathway|0.257|0.20722954|19.37%|0.20772859|19.17%|0.20509621|20.20%|
|worst|Early|0.0312|0.02511730|19.50%|0.02470042|20.83%|0.02481504|20.46%|
|worst|Late|0.05|0.03945744|21.09%|0.03937488|21.25%|0.03848863|23.02%|
|worst|Ordering|0.0497|0.03904390|21.44%|0.03875133|22.03%|0.03777911|23.99%|

All six runs passed these binary checks with zero violations. There is no percentage allowance for schema, frozen-source integrity, finite results, availability padding, magnitude bounds, coefficient bounds, curve range or monotonicity. Event bins are inclusive, censor ties favor death, and exact predicted ranking ties cost one half. The prefix and operator hashes and all numerical limits match the published contract.

|Suite|Run|Reward|Site checks passed|Grade seconds|Run upper estimate (s)|Peak cgroup MiB|
|---|---:|---:|---:|---:|---:|---:|
|dev|1|1.0|60/60|15.243|22|832.9|
|dev|2|1.0|60/60|12.057|16|830.5|
|8623761|1|1.0|60/60|14.948|20|832.2|
|8623761|2|1.0|60/60|12.764|16|830.2|
|51693721|1|1.0|60/60|13.084|18|827.7|
|51693721|2|1.0|60/60|13.055|19|828.4|

The repeated numerical rows, means and maxima are identical within each pair. Grade seconds include generation, worker startup, model calls and scoring. The run estimate uses first log creation through last write plus one second for timestamp resolution, including Docker startup and imports on these fresh runs. The slowest such interval leaves at least 27.3× under the 600 second verifier cap. Memory comes from memory.peak inside a 3 GiB cgroup with equal memory and swap limits. GPU memory is zero. Harbor declares 4096 MB as specified.

## Wrong controls

All controls use the same final image, development inputs and grader. Values below are site means. The last columns count sites exceeding any single-site limit and sites exceeding two or more.

|Control|Reward|Center|Pathway|Early|Late|Ordering|Failed sites|Multi-axis sites|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|nop|0.0|1.36648779|1.23569673|0.18204241|0.29216837|0.46045703|12|12|
|standalone_bypass|0.0|1.36648779|1.23569673|0.18204241|0.29216837|0.46045703|12|12|
|decoupled_or_static|0.0|0.69940259|0.78449523|0.09865759|0.16184017|0.20339461|12|12|
|strong_competent_baseline|0.0|0.22022970|0.26177720|0.03296054|0.05834129|0.04627988|11|8|
|fixed_hazard|0.0|0.13670674|0.18174202|0.04789361|0.04535878|0.03637590|10|3|

* nop uses the unchanged image.
* standalone_bypass installs and imports a complete alternative module containing the reference methods but leaves the active source alone. It must produce the starter's scores.
* decoupled_or_static uses paired least squares with local QC per stream and the reference hazard calibration.
* strong_competent_baseline shares the reference paired regression recovery, volume corrections, QC, full covariance and censored calibration. It initializes from the marginal posterior modes, then performs up to ten conditional coordinate sweeps on the full precision matrix and Gaussian shrinkage. This tests joint ambiguity beyond competent local optimization.
* fixed_hazard restores everything upstream with the reference and transports a population intercept and slope unchanged. This isolates the need for site follow-up.

### Competent baseline by site

|Site|Center|Pathway|Early|Late|Ordering|Exceeded site limits|
|---:|---:|---:|---:|---:|---:|---|
|0|0.19320490|0.23143704|0.02239595|0.04972925|0.03979695|Center|
|1|0.31962909|0.35344753|0.04530151|0.08910685|0.06682142|Center, Pathway, Early, Late, Ordering|
|2|0.21686196|0.26015124|0.03771997|0.06242090|0.04743392|Center, Pathway, Early, Late|
|3|0.23468347|0.27553657|0.03292843|0.05061016|0.04152891|Center, Pathway, Early, Late|
|4|0.24057737|0.27569273|0.03764133|0.05858143|0.04956794|Center, Pathway, Early, Late|
|5|0.23057740|0.27514430|0.03769195|0.06013032|0.04895197|Center, Pathway, Early, Late|
|6|0.17541399|0.21505381|0.02350155|0.05490699|0.04037429|Late|
|7|0.18561173|0.21179297|0.01890408|0.03988640|0.03760502|none|
|8|0.22361932|0.27761853|0.03774893|0.06934831|0.05160667|Center, Pathway, Early, Late, Ordering|
|9|0.19152273|0.22786513|0.02701297|0.04275051|0.03908098|Center|
|10|0.21674599|0.26303828|0.03999081|0.06234202|0.04140292|Center, Pathway, Early, Late|
|11|0.21430844|0.27454824|0.03468895|0.06028230|0.05118754|Center, Pathway, Early, Late, Ordering|

## Reproduction and limits

From the private directory use ./build, ./run oracle, ./run oracle 8623761, ./run oracle 51693721 and ./run CONTROL with a listed control name. The build uses the authorized tag and every run uses automatic removal, network disabled, two CPUs and the four requested thread variables set to two. The development path invokes tests/test.sh and reads Harbor reward.txt. Alternate seeds call the same grade.main with a different seed in a fresh container. Numerical logs under logs/ preserve full precision. No model-agent trial or Harbor service deployment was performed. Results establish separation for these controls only. The worker boundary isolates scoring from incidental module changes. It provides no security guarantee against malicious root access.
