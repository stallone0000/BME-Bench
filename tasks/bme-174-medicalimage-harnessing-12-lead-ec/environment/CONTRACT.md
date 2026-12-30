# Paced ventricular wall reconstruction

## Entry points and submission

The evaluator calls `pipeline.reconstruct(case)` once per phantom in one Python 3 process, with NumPy and SciPy available. All five beats belong to one phantom. Each call is independent. This is retrospective fitting, so all samples of the four recorded beats are available together. No inter-case adaptation, external data, verifier inspection, network, subprocesses or persistent files. Use deterministic computation. Keep working memory below 3 GiB including the interpreter. The entire verifier has 600 seconds on two CPU cores, with single-threaded BLAS.

Leave `pipeline.py` and `geometry_functions.py` byte-identical. In each of the two files below, replace the indicated method and optionally add methods or module-level definitions after the fixed prefix. Bytes before the indicated `def` line are checked. Both files must change. You may import additional local modules. Keep the supplied classes, constructors and upstream computations active. No monkey-patching or replacing the pipeline. Inputs are read-only.

* `electrophysiology_functions.py` defines `ElectrophysiologyAPDmap.fit(self, case, nominal, ecg)`. Return two float64 NumPy arrays `D, R`, each of shape `(N,)`. The argument `nominal` is the template duration in ms at each node as computed by the supplied class. The argument `ecg` is the instance used below.
* `ecg_functions.py` defines `PseudoEcgTetFromVM.predict(self, case, baseline, response)`. The last two arguments are the returned D and R. Return a float64 NumPy array of clean signals `Y` of shape `(5,8,81)` in calibrated units for those exact fields, including the four observed conditions. The pipeline returns the tuple `(D,R,Y)`.

Every output value must be finite. Per node, 150 ≤ D ≤ 400, 0 ≤ R ≤ 100 and D + R ≤ 450, all in ms. A single invalid output, runtime error, source check failure or inconsistent replay fails the task. The schema smoke check has dummy values and lies outside the physiological distribution.

## Data dictionary

All indices start at zero. Each value is a NumPy array. Indices, times and activation maps are int64. Other values are float64 including zero-dimensional scalars. N is 216–252 nodes and E is 720–840 nondegenerate tetrahedra on a curved, truncated ventricular wall. Only the listed elements belong to the tissue. There is no padding or implied connection across a cavity.

| Key | Shape | Meaning |
|---|---|---|
| xyz | N,3 | Node positions in mm, common Cartesian frame, origin near wall centre, positive axes toward subject left, anterior and base |
| tet | E,4 | Node indices in element-local order, either orientation |
| axes | N,3,3 | Rows are orthonormal fibre, sheet and normal directions in world coordinates |
| speed | 3 | Positive propagation speeds in that order, mm/ms |
| ghost | scalar | Self distance in mm for spatial coupling |
| vc | N,4 | Normalized apex to base, inner to outer wall, transverse and posterior to anterior coordinates, increasing from 0 to 1 |
| template | 6 | Minimum and maximum nominal duration in ms, then four signed weights in vc order |
| reserve | N | Nominal prolongation at unit challenge, ms |
| basis | N,37 | Dimensionless atlas columns shared across conditions |
| electrode | 10,3 | Positions in mm in the same frame, ordered LA, RA, LL, RL, V1 through V6 |
| scale | scalar | Positive factor converting raw lead signals to calibrated units |
| lat | 5,N | Prescribed local activation instants, integer ms from the first breakthrough of each beat, 0 through 88 |
| level | 5 | Dimensionless challenge fractions, four in [0,0.5] including two zeros, then 1 |
| time | 81 | Absolute sample instants 150 through 550 ms inclusive, every 5 ms from the beat clock origin |
| table | 101,600 | Transmembrane potential in mV by local duration and integer age |
| observed | 4,8,81 | Noisy calibrated ECG in beat, lead, time order |
| mix | 8,8 | Invertible pickup mixing matrix, rows in lead order, columns in disturbance source order |
| sigma | 4,8 | Positive innovation standard deviations by recorded beat and source, in calibrated units |
| rho | scalar | Temporal correlation coefficient per 5 ms sample in (0,1) |

## Clean signal definition

The two fields are intrinsic durations before spatial coupling. A node's duration on beat b is D plus `level[b]` times R. Table row j corresponds to 150 + 3j ms. Use the tabulated voltage at an exact knot including both endpoints and linear interpolation between the two bounding rows elsewhere. Column zero is the local activation instant. The column at absolute time t is indexed by t minus the local activation time, with constant extension of the first and last columns outside 0 through 599. Sampling has no temporal filtering, wrap or additional delay.

The supplied `ecg.geometry.S` is the row-normalized spatial averaging matrix for this geometry. Row i acts on a column of simultaneous nodal voltages, including node i itself. Only the mesh edge neighbours participate. For a sample at t, its spatial averaging count is the number of instants in 100, 120, …, 440 ms that are ≤ t. Every application is synchronous on the same sample. After 440 ms the count stays at 18. There is no coupling between sample times or beats.

The measured quantity at an electrode is the sum over tetrahedra of the dot product between that element's spatial voltage gradient and `ecg.dr[electrode,element,:]`. This vector already includes the element's fraction of total absolute volume and the centre-to-electrode convention (centre minus electrode). The gradient is that of the unique affine voltage interpolant in world coordinates, in mV/mm. `ecg.dxyz[element]` maps the column of the first three local voltages minus the fourth to this gradient. Lead order is I (LA minus RA), II (LL minus RA), then V1 through V6 each relative to the arithmetic mean of LA, RA and LL. RL contributes nothing. The calibrated value is the raw lead difference times scale, with no extra sign, normalization or baseline correction. The first stored sample has the same rules as all other samples.

## Phantom and recording uncertainty

These are statistical properties of the hidden fields. Estimates need only satisfy the output and replay conditions above.

* True D and R consist of nominal and reserve respectively plus a linear combination of the basis columns for each field. The first five columns represent an intercept and centred anatomical coordinates. Their coefficients are independent zero-mean normal draws with standard deviations 4 ms for D and 3 ms for R.
* Four distinct columns among the remaining 32 overlapping regional profiles are active, uniformly chosen without replacement. The same regions affect both fields. Each active coefficient has independent equiprobable sign and uniform magnitude between 70% and 130% of 22 ms for D or 17 ms for R. Remaining coefficients are zero. Draws are conditioned on D > 165, 4 < R < 90 and D + R < 435 everywhere.
* Observed beats have additive source disturbances mixed by left multiplication with `mix`. The clean ECG itself is already in lead coordinates. Each source and beat has its own constant normal offset of standard deviation 0.1 plus a first-order autoregressive disturbance initially zero one sample before index zero. Each sample contains rho times the preceding disturbance plus the current innovation. The offset is outside this recurrence.
* Innovations are independent zero-mean normal draws with the supplied sigma, plus intermittent independent zero-mean normal interference of standard deviation 18 times sigma. A burst may start independently at each sample with fixed probability in [0.05,0.12] specific to the regime. A start affects that sample and the following two, clipped to the record. Overlap counts once. There is no burst history before sample zero. Source processes and beats are independent before mixing. The fifth beat has no observation.

## Binary evaluation

The verifier recomputes clean signals F from your fields independently. Maximum absolute deviation of Y from F across all elements must be ≤ 1e-7 calibrated units per case. Scores use F. Let d and r be the true fields, G their clean ECG, e = (D + R) − (d + r), and RMS the square root of the unweighted mean of squared entries over all indicated indices. Each unordered pair of different vertices sharing a tetrahedron is one edge, counted once across the entire mesh. Edge order and orientation do not affect the score.

There are 12 hidden regimes with 50 independent phantoms each. Compute each error per phantom first. The pooled column limits the arithmetic mean of all 600 errors on that axis. The worst column limits the largest of the 12 within-regime arithmetic means on the same axis. All inequalities are inclusive, with no rounding, omitted samples or tolerance beyond the replay tolerance. Scores never use a fitted time shift, lead permutation, sign flip or amplitude rescaling.

| Error | Per phantom | Pooled ≤ | Worst ≤ |
|---|---|---:|---:|
| Resting duration (ms) | RMS(D − d) over nodes | 0.247 | 0.362 |
| Prolongation (ms) | RMS(R − r) over nodes | 0.667 | 0.935 |
| Full-challenge spatial differences (ms) | RMS(e[i] − e[j]) over edges | 0.520 | 0.724 |
| Recorded-condition signal (milliunits) | 1000 × RMS(F − G) over beats 0–3, all leads and samples | 3.10 | 3.99 |
| Held-out signal (milliunits) | 1000 × RMS(F − G) over beat 4, all leads and samples | 7.84 | 9.92 |

Reward is 1.0 only when every check passes, otherwise 0.0.
