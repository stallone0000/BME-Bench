# Registry transfer contract

## Scope

Each case is one synthetic head and neck cancer registry at the postoperative landmark. All six possible streams precede or coincide with that landmark. The estimand is all-cause survival conditional on the available pathway. The benchmark uses feature-level phantoms, including paired slide regions, and synthetic follow-up. Scores have no diagnostic or therapeutic use.

Implement the two methods after the `# SITE EXTENSIONS` line in `/workspace/pathway.py`. Keep the file through that line (including its LF) and all of `relations.py` byte-identical. Their hashes are checked. You may add helpers after the marker and import your own Python modules from the workspace. The verifier loads the source of pathway.py directly. Only the methods below supply predictions. The graph is evaluated in a separate process from its frozen source.

Use only the supplied data and installed offline CPU packages. Keep the computation deterministic, seed any randomness, and stay within two CPU threads and 3 GiB total memory including the verifier. The entire suite has a 600 second timeout. No external state, access to verifier internals, cross-site learning, manipulating the runner, or modifying the fixed model. A fresh Pathway instance serves both calls for one site. Multiple sites share a Python interpreter. The small smoke call uses arbitrary data and reduced sizes and checks only interface compatibility.

## Inputs at a site

There are three disjoint patient groups, all in local row order.

* A bridge panel of 1,024 patients has complete paired measurements from the local and canonical systems. It has no outcomes.
* A retrospective cohort of 8,192 patients has local measurements and observed follow-up.
* A transfer cohort of 8,192 patients has local measurements only.

Rows are independent patients. No row linkage across groups is intended. Joint use of the two local feature batches is allowed. Only retrospective outcomes may inform calibration. Array indices start at zero. Features and quality readings are finite dimensionless float64 NumPy arrays. The six stream positions are fixed.

|Index|Stream|Step|
|---|---|---|
|0|Background clinical record|1|
|1|Clinical staging|2|
|2|Blood profile|2|
|3|Resection pathology|3|
|4|Lymph node slide|3|
|5|Primary tumor slide|3|

Every stream has four canonical coordinates in order of frailty, primary disease burden, nodal involvement and inflammatory load. These are standardized latent features, with correlated patient characteristics, shared step effects and stream-specific variation. Each slide center represents two regions. No raw pixels, text tokens or physical spatial coordinates are involved.

The local systems use three coexisting encoder versions per stream. Within a site and stream each version has a stable but unknown affine coordinate frame, including possible reflections, rescaling and offsets. Measurements are noisy even within version. Version use can be correlated within a patient and can shift in prevalence since the bridge panel. A scalar acquisition quality reading is a noisy version indicator on a common scale, tending to increase with version. It is neither a probability nor a reliable label. The panel covers all versions, but assignments are unavailable throughout. The latent clinical population within a site is shared across groups. Availability can depend on disease burden. Across sites, case mix, frames, migration history, measurement precision, coverage, baseline hazards, risk effects and loss to follow-up can all vary.

## First call

`harmonize(self, paired, reference, qc_ref, observed, qc, present)`

|Input|Shape|Meaning|
|---|---|---|
|paired|1024 × 6 × 4|Local bridge measurements|
|reference|1024 × 6 × 4|Clean canonical centers for the same patients and streams|
|qc_ref|1024 × 6|Local bridge quality readings|
|observed|16384 × 6 × 4|Local centers, retrospective rows followed by transfer rows|
|qc|16384 × 6|Corresponding quality readings|
|present|16384 × 6|Boolean availability, true for an existing leaf|

Return one NumPy float32 or float64 array shaped like observed, in the same row and stream order, of estimated clean canonical centers. All entries must be finite in [−10,10]. For absent streams both input fields are zero padded and the returned center must be exactly zero. A present value of zero is valid. Streams 0, 1 and 3 always exist. No imputed leaf or incident edge is added for an absent stream.

The frozen `evaluate(centers, present, contrast)` defines intermediate states and raw scores exactly. It uses float32. For streams 4 and 5 the grader holds a common within-slide contrast for each patient and stream, shape (16384,2,4) in that order. The first and second patches use center plus and minus this vector respectively. It is unchanged between clean and restored runs and is unavailable at harmonization. The first return is the post-temporal state (16384,3,8) in step order 1,2,3. The second is the raw score (16384,10). Graph batches have no interpatient edges or shared normalization statistics.

## Second call

`calibrate(self, scores, stop, event)`

* scores is the retrospective part of the restored raw scores, float32 shape (8192,10).
* stop and event are int64 vectors of length 8192 in matching order.
* Bin j covers months (6j, 6(j+1)] since surgery for j from 0 through 9. All patients start alive at month zero. stop is the last observed bin index, inclusive. event equals 1 for death in that bin and 0 for right censoring alive at its end. A death wins a simultaneous censoring tie. Prior bins are event-free. Later bins have unknown outcomes. Survival through 60 months without earlier loss gives stop 9 and event 0. Censoring is conditionally independent of the event process.

Return a finite NumPy float32 or float64 array of shape (10,2). Row j contains the local intercept in [−7,−0.25] and positive slope in [0.2,3] for bin j. These apply to all transfer patients. Local effects vary smoothly over time and are shared by the retrospective and transfer cohorts.

For raw score z in a bin, the conditional event probability is sigmoid(intercept + slope × z). Survival at the end of bin j is the product through j inclusive of one minus each conditional probability, with initial survival one. The grader uses float64 for calibration and survival. Each curve must be finite, nonincreasing and within [0,1]. There is no interpolation, extrapolation, rolling window or additional padding. Clean targets use the same graph and availability with the latent canonical centers and the site's true coefficients. These probabilities generated the retrospective events. Evaluation uses the latent curves directly.

## Acceptance

All five errors are lower-is-better. RMS means the square root of the arithmetic mean of squared elementwise differences from clean targets, across all specified indices. Graph state subtraction is in float32 before float64 squaring. Submitted centers are promoted to float64 for comparison.

|Error|Per-site definition|Mean limit|Single-site limit|
|---|---|---:|---:|
|Center|RMS over all available leaves and four channels of both local cohorts|0.167|0.188|
|Pathway|RMS over both local cohorts, all three post-temporal states and eight channels|0.222|0.257|
|Early|RMS over transfer survival at bins 0–3 inclusive|0.0248|0.0312|
|Late|RMS over transfer survival at bins 4–9 inclusive|0.0405|0.0500|
|Ordering|Mean discordance over all unordered transfer patient pairs|0.0417|0.0497|

For ordering, risk is the negative sum of the ten end-bin survival probabilities. A reversed risk order costs 1, an exact predicted tie costs 0.5 and agreement costs 0. Clean risks are distinct. No rounding or tolerance applies.

The grader takes the unweighted arithmetic mean of each site's error across 12 sites, after computing the site-level scores. Reward is 1.0 only if all five means and every individual site score are at or below the corresponding limits, and all interface, execution and invariant checks pass. Otherwise reward is 0.0.
