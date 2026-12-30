# Dose calibration from pooled imaging plates

## Deployment boundary

The editable source is `/workspace/panel/ot.py`. Implement `Transport(Geometry).fit_distance_function(self, data)` there, including any helpers. Keep the inherited geometry and the supplied package interface. Only the panel Python files shipped here and `run.py` are staged for scoring. The initializer, geometry, layers, models and runner are checked byte for byte. Extra workspace files are ignored. Use installed packages, deterministic CPU computations and the supplied data alone. No network, external models, grader access, state between plates or writes to the package. There is no training set elsewhere.

The runner constructs one Transport per plate. It passes the same dictionary to the constructor and the method. Return a finite NumPy ndarray of dtype float64 and shape (G,9,N), one scalar travel distance per gate, dose and original input cell, in that order. Grading uses one isolated Python process for 36 plates with a 480 s total subprocess timeout, 2 CPUs and a 3 GiB working memory budget. The verifier has 600 s overall. Neither time nor allocation size earns points. For a local plate, `python3 run.py plate.npz field.npy` accepts a dictionary saved by NumPy without pickled objects. The tiny smoke input tests shapes only and has no biological meaning.

## Input and coordinates

One assay contains G = 160 independent phenotypic gates. Each gate has N = 40 equal-mass control representatives. A representative is a 48-vector of nonnegative log-intensities in calibrated units. The gates are separate populations on the same plate. There is no ordering across gates. Cells are shuffled within each gate, and marker order is fixed across all arrays. All indices start at zero. All arrays are float64 except counts.

|Key|Shape|Meaning|
|---|---|---|
|x|G,N,48|untreated population|
|layers.0.weight, layers.0.bias, layers.0.alpha|(48,48), (48,), ()|first layer state|
|layers.1.weight, layers.1.bias, layers.1.alpha|(1,48), (1,), ()|output layer state|
|dose|9|positive dimensionless concentrations relative to a reference concentration, natural logs equally spaced from −2 to 2 inclusive|
|mix|3,5|known nonnegative fractions of five exposure groups in each of three acquisition wells, each row sums to one|
|reporter, bias|(G,48), (G,)|unit vector and additive intercept for the second detector|
|sigma|G,2|positive Gaussian noise standard deviation in each detector's units|
|edge|G,2,23|strictly increasing finite histogram cuts|
|counts|G,3,2,24|int64 event counts, in gate, well, detector, bin order, positive total per histogram|

These are independent end-point measurements. There is no time sequence, causal window, spatial grid or padding. The supplied `self.score` (G,N) is minus the frozen scalar network output. `self.direction` (G,N,48) points toward increasing score and has unit Euclidean length. The deployed model defines the geometry completely. `self.transport(field)` evaluates all reconstructed intensities, shape (G,9,N,48). Travel is along each fixed direction in marker units with no clipping, recentering or renormalization. On these plates the score increases by the travel distance along the entire admissible ray. There are no hidden activation ties at the controls. Rank within a gate is ascending untreated score, breaking exact ties by smaller input index.

## Assay law

The latent response of each representative is saturating. At concentration c its true distance is A divided by (1 + (C/c)^h). A is the asymptotic displacement, C is the half-response concentration and h is positive cooperativity. Their natural logs vary smoothly with fractional rank (r + 0.5)/N within each gate. The phantom uses low-frequency profiles with flat endpoint derivatives and no frequencies above three cycles per unit fractional rank. Higher frequencies usually have smaller amplitude. Gate-level values vary across the plate. Typical A, C and h are of order one. Only the predicted distances are required as output. Gate means, response texture, detector noise, exposure overlap, event yields and heterogeneity of cell directions can differ between plates.

Each recorded event in gate g and well w comes from dose index 2j with probability mix[w,j], j from 0 to 4. The other four doses have no direct observations. Conditional on that dose, every representative in the gate has probability 1/N. For its transported marker vector y, detector 0 has noiseless value minus the frozen network output at y. Detector 1 has noiseless value reporter[g] dot y + bias[g]. Each detector acquires an independent population. Equal bin indices across detectors have no pairing meaning.

For detector p, the measured value is its noiseless value plus independent zero-mean normal noise with standard deviation sigma[g,p]. Extend the listed cuts on the left and right with negative and positive infinity. Bin b includes its lower cut and excludes its upper cut. The two exterior bins retain all tail mass. No discarded events or background corrections. Each histogram is a multinomial sample of the indicated event total. Define P(field) as the exact probability of each bin under this law, averaging over the dose mixture, representatives and noise. The grader uses the clean P of the hidden field for distributional error. The realized histogram is noisy.

## Validity and scoring

All of the following are required for every plate. Each distance must be in [0,6]. Distances for the same representative must be nondecreasing with dose. Every reconstructed marker must be nonnegative. At each dose the final scores in the original ascending rank order must remain nondecreasing within each gate. Equalities are valid. For each of these scalar inequalities a violation of at most 1e-8 is tolerated. No clamping is performed for scoring. A missing result, exception, timeout, wrong dtype or shape, nonfinite value or hard violation fails the task.

For one gate let e[d,i] be the returned distance minus the hidden true distance. Let y and y* be the corresponding predicted and true reconstructed vectors. Throughout this section RMS means the square root of the arithmetic mean of squares, with equal weight for all indicated entries. Five errors are computed separately within each gate.

* **Cell** is RMS of e over all nine doses and all N cells. This is also RMS of the Euclidean cell reconstruction distances.
* **Mean** is RMS over doses of the Euclidean norm of the mean over cells of y[d,i] − y*[d,i]. No division by marker count.
* **Local** is RMS of adjacent differences of e in untreated rank order, over all doses and all N−1 neighboring pairs within the gate.
* **Dose** is RMS of e[d+1,i] − e[d,i] over all eight successive dose intervals and all cells. Both difference metrics use raw first differences, without wraparound, extrapolation or division by spacing.
* **Detector** is the square root of half the mean over all six well-detector combinations of the sum over 24 bins of (√P(prediction) − √P(truth))². All histograms have equal weight regardless of count.

Each of 12 regimes contains three independently generated plates. For each metric, the regime score is the arithmetic mean of its 480 gate scores. The pooled score is the RMS of the 12 regime scores. Every pooled score and every individual regime score must be at most its respective limit in the table. Comparisons use unrounded float64 results with no additional tolerance. Reward is 1 for a complete pass and 0 otherwise.

|Error|Pooled ceiling|Every regime ceiling|
|---|---:|---:|
|Cell|0.01625|0.02000|
|Mean|0.00546|0.00620|
|Local|0.00392|0.00478|
|Dose|0.00968|0.01327|
|Detector|0.00448|0.00512|
