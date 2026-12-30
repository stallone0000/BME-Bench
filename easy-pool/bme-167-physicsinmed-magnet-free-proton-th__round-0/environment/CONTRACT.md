# Controller and dosimetry contract

## Integration

Replace each final indented `raise NotImplementedError` below with the method body. Everything through the preceding newline in each module must stay byte-identical. Additional helpers may follow in those same files. The worker, both calibration files and smoke script are fixed. Each case runs in a fresh Python process using only these workspace files and the installed environment. No persistent state, external files, network, GPU or access to the evaluation harness. Do not patch the driver, provided methods or interpreter. Treat inputs as read-only. Use deterministic computation. CPU allocation is two cores, with a 3 GiB working memory ceiling. The entire verifier has 600 seconds including replay. Each planning worker has 45 seconds. The smoke test, read-only input check and small physics checks each have 30 seconds. Each calibration probe has 25 seconds.

1. `TimeCalculation/SVB.py` — `OrderPoints_SVB.get_time_point(case)` returns a flat sequence of K existing `Point` objects in the order defined below.
2. `Simulations/SimuPT.py` — `Environment.breath_shift(case, points)` returns a real numeric array `beams[S,K,V]` in Gy per unit weight. Use the provided calibration and `generate_beam` kernel. Every candidate column is audited, including unused alternatives.
3. `WeightOptimisation/Optimisation.py` — `Optimisation.otimizing_weights(case, beams)` (spelling as given) returns `(ids,w)`, two length-N arrays. Use integer global column indices and real weights. The supplied worker accumulates dose and calls the fixed `hard_radiation_criterion`.

All outputs must be finite. The checker converts real results to binary64. Maximum absolute errors allowed are 1e-9 for point fields, 2e-7 Gy for unit columns, 2e-6 Gy for total dose and 1e-8 in each report field relative to the worker's own accumulated dose. No rounding or tolerance applies to schedule legality or performance limits. Plan ties are unrestricted. Repeated runs on identical inputs must agree within 1e-12 absolute difference on every output.

The simulator must respond to changes in the supplied integral dose and stopping power tables. The optimizer must use the supplied columns, including when a common calibration factor scales them. In a separate integration check with all columns multiplied by 2.5, the mean target dose across all scenarios and target sites must lie in [9, 11] Gy. The performance limits below apply to the unscaled acceptance cases.

## Inputs and frames

Each case is a dictionary of NumPy arrays. Lengths come from shapes. All indices are zero-based. The inputs describe an offline planning problem. All scenarios are available at once and equally weighted. There are no future observations or adaptation between deliveries.

| Key | Shape | Meaning |
| --- | --- | --- |
| hu | 41 × 31 × 100 | Rest CT, Hounsfield units, ordered x,y,z |
| vox | V × 3 | Scored rest voxel centers, integer mm, x,y,z |
| lab | V | 0 target, 1 distal tissue, 2 entrance tissue |
| couch | N × 2 | Beam axis x,y at each reservation, mm in the frame of the stationary anatomy |
| gates | N × G | Available trigger times in ms |
| delay | N × R | Range-specific switching latency in ms |
| ranges | N × R | Peak water-equivalent depth in mm after switching |
| dwell | N | Pulse duration in ms |
| clock | L | Strictly increasing local time samples in ms, starting at 0 |
| traces | S × N × L | Mobile compartment displacement in mm along x at the clock samples |

Sizes are positive, N ≤ 100, G ≤ 6, R ≤ 8, S ≤ 6, L between 2 and 256, V ≤ 500, K = N G R ≤ 2500. All three labels occur. Each listed voxel has equal weight within its label. There is no dose objective on unlisted sites. Beam direction is +z. CT index (i,j,k) has center (−40+2i, −30+2j, k) mm. All scored coordinates are on this grid with 1 ≤ z ≤ 98. The z origin is the first sampled entrance plane. The plane z=34 is fixed and z=35 is mobile. Scored sites exclude both interface planes (z=34 and z=35). The fixed region may contain a wedge with spatially varying stopping power.

## Reservations

A slot is one independent, already settled couch and machine reservation. Each has its own clock origin and prescribed initial energy state. Travel, settling and inter-slot resets are included in the reservation allocation. There is no clock carry, wait cost, cross-slot exclusion or further switch time. There is exactly one chosen column per slot, even at zero weight. Additional pulses or splitting fluence over alternatives are forbidden.

For slot i, gate g, range r the global column is `(i*G+g)*R+r`. Input order controls numbering even at ties. Its Point has x,y from couch, z equal to the range (water mm), t equal to trigger plus delay (start of exposure in ms), and `sections` equal to i (constructor keyword `section`). The remaining fields are unused. All start and end times lie in the closed clock domain. Each `ids[i]` must belong to slot i. Each `w[i]` is in [0,2.5] and represents integrated fluence, with no additional duration factor. Return a single schedule and weight vector for the entire ensemble.

## Unit column definition

Motion between clock samples is linear. At an exact knot use that knot, including the final sample. No phase wrapping, shifts in y or z, extrapolated motion, temporal filtering or integer rounding. The specified exposure has three samples at start, midpoint and end, with respective fractions 1/6, 4/6 and 1/6 of the integrated fluence.

At a sample the material centered at (x,y,z) is at (X,y,z), where X equals x in fixed tissue and x plus the signed displacement in mobile tissue. The nozzle axis does not move with the liver. Dose is reported at the original material center. Spatial coordinates and table ranges remain continuous.

Stopping power is dimensionless. `Environment.HU_to_RSP` columns are HU **plus 1000** and relative stopping power. Values at CT centers use linear interpolation with endpoint clamping. Spatial interpolation acts on stopping power. The water depth of the scored material is the sum of the 1 mm layers from 0 **through z inclusive** on the ray parallel to +z at (X,y). In a fixed layer the corresponding CT x coordinate is X. In a mobile layer it is X minus that same displacement. Fractional x uses linear interpolation between adjacent grid centers with nearest-edge extension. At or beyond either endpoint (−40 or +40 mm), the CT sample equals that endpoint’s value. The lateral beam profile still uses the actual world X, even outside the CT. No y or z interpolation is needed. The volume factor is the centered z difference of these cumulative ray depths at z+1 and z−1 divided by 2 mm, holding the world ray fixed. The lateral translation has unit volume factor.

The existing kernel defines the lateral profile and absolute normalization. Its mesh attributes are the world sampling coordinates X,y and the cumulative water depth in mm. Its x and y arguments are the stationary beam axis. The z argument is a depth offset placing table index 194 at the requested range, i.e. 194 minus the range in mm. Row j of `Simulations/beam.dat` gives the integral and width at j water mm, from j=0. Both use linear interpolation with endpoint clamping. Unit integrated weight corresponds to kernel intensity 2000 before exposure fractions and the local volume factor. Each contribution includes both factors exactly once. Total dose in each scenario is the sum of selected unit columns scaled by their respective weights. No spatial truncation, subsequent normalization, tissue masking or further interpolation is part of this definition.

## Binary acceptance

There are 12 independent cases. Every integration, physical and performance check must pass. Replay uses binary64 reference columns and the submitted schedule. For each case let T be the S × target-site dose matrix in Gy, and B the corresponding distal matrix. RMS is the square root of the arithmetic mean of squares over **all** entries, including zeros. Positive part means max(value,0) elementwise. Motion centering subtracts the per-site arithmetic mean over scenarios, including the nominal scenario.

| Error in Gy | Per-case statistic | Mean ceiling | Each case ceiling |
| --- | --- | ---: | ---: |
| Cold | RMS of positive part of 9.5 − T | 0.084 | 0.090 |
| Hot | RMS of positive part of T − 10.45 | 0.056 | 0.062 |
| Motion | RMS of scenario-centered T | 0.073 | 0.091 |
| Distal | RMS of B | 4.98 | 5.40 |

Mean ceilings apply to the unweighted arithmetic mean of the 12 case statistics after taking each RMS. Equality passes. In **every scenario of every case** the following additional limits apply.

* No target or entrance voxel may exceed 12 Gy. No distal voxel may exceed 9.2 Gy.
* D95 must be at least 7.8 Gy. For M target sites this is the value at zero-based index floor(0.95 M) in descending dose order, without interpolation. Equal doses are interchangeable.
* V95 must be at least 70 percent. This is 100 times the fraction of target sites receiving at least 9.5 Gy, including equality.

The fixed report fields are V95 in percent, D95 in Gy, maximum target dose as a percent of 10 Gy and maximum over both non-target labels in Gy. These limits apply only to this phantom benchmark. The tiny smoke case checks the interface only.
