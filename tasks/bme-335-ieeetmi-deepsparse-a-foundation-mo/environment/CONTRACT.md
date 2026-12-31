# Subtraction CBCT reconstruction contract

## Submission boundary

Work in /workspace with Python 3, offline and CPU only. In encoder.py and point_decoder.py replace the sections starting at the indented `# Extension` comments. Keep all preceding code byte-for-byte. You can add helpers, imports and classes below those markers. Only these two files are taken from your submission. Keep geometry.py, sampling.py, quant.py, model.py and system_cbct.py unchanged. The verifier checks the fixed code and loads the modules in a clean directory. No separate entry point runs.

* `EncoderV_mv.calibrate(self, scan)` returns a pair `(views, state)`. Supply your estimate of the nominal, noiseless projections of the enhancement alone, in the input view order. Shape is (M,D,D). Values are dimensionless in [0,2].
* The system computes `response = embed(model, scan, views)` with the fixed model. This is a float32 (N,N,N) field of projected feature values, in the same spatial frame as the output. Both the full and half resolution paths participate. It is a feature field with projection units.
* `PointDecoder.reconstruct(self, scan, views, response, state)` returns one (N,N,N) enhancement volume in inverse mm with values in [0,0.03]. The views argument is a float64 copy. State is your own in-memory object returned by calibrate, passed unchanged. The complete scan is available at both stages.
* Both returned arrays must be ordinary finite NumPy arrays of native float32 or float64. Bounds are inclusive, checked after promotion to float64. No automatic clipping. Use the supplied model as provided. Do not modify the scan, replace fixed methods, access the grader or other cases, or use files or external processes for inference. Each scan is independent and must be handled deterministically. A fresh model is constructed per scan in a persistent interpreter. Keep total memory below 3 GiB. Verification has two CPU cores and 600 seconds including scoring.

Run `python3 smoke.py` for one small blank input that checks the interface only.

## Coordinates and acquisition

Scan attributes are ordinary scalars or float64 arrays. Graded volumes have N = scan.n = 20 and voxel edge s = scan.spacing = 4 mm. The square detector has D = 28 samples per axis with spacing scan.pitch in mm. Source to origin and source to detector distances scan.dso and scan.dsd are in mm. The distances and pitch can change between scans. All arrays use zero-based axes with the last index fastest in C order.

Each of M = 6, 8 or 10 exposures has one entry in scan.angles (radians, in acquisition order, no angular wrapping or duplicates) and scan.flux (incident photon count expectation per pixel). These are sparse views over at most half a rotation. Use the supplied angles exactly. All exposures see the same enhancement field. There is no temporal interpolation or causal restriction within a scan.

The first two volume indices increase with physical x and y. The third increases toward negative physical z. Centre each index by subtracting (N−1)/2 and scale by s before applying that sign convention. At angle a, write X = x cos(a) + y sin(a) and Y = −x sin(a) + y cos(a). The source is at X = dso. Detector row and column coordinates are

    (r,c) = (D−1)/2 + (z,Y) * dsd / ((dso−X) * pitch).

The scalar centre is added to both components. The first detector index is the row. For the unit conventions above, scan.coordinates() returns these pairs normalized to [−1,1] at the first and last sample centres, with no clipping, shaped (M,N³,2). The optional resolution argument samples the same outermost voxel centres with a different number of uniformly spaced points per dimension.

The phantom uses a discrete cone operator A. The contribution of voxel value h at a projected centre (r,c) to detector element (i,j) is

    s h max(0,1−|r−i|) max(0,1−|c−j|).

Sum over voxels. Off-panel contributions vanish without renormalization. There are no other distance or angular weights. Integer coordinates place full weight on that sample. This operator defines the reference data and scoring even at oblique views.

## Observations and unknowns

scan.ref and scan.log have shape (M,D,D). The former is an accurately registered pre-contrast log projection B. Let H be the unknown nonnegative change in linear attenuation and P = A H. H contains localized uptake and branching structures with partial-volume boundaries. It is static across the arc. The background can include high attenuation material.

For each exposure the incident object projection is B + P. Its shifted image W at detector (i,j) samples this sum at (i−dr,j−dc) using bilinear interpolation with zero-valued samples outside the detector. The expected log signal before noise is

    T = g W − b W² + a0 + a1 (2i/(D−1)−1) + a2 (2j/(D−1)−1).

Unknowns can change at every exposure. Displacements are within two pixels on either axis, g is in [0.9,1.1], b in [0,0.05] and each plane coefficient in [−0.025,0.025]. scan.log contains ln(flux / max(1,C)) where C is a Poisson draw of mean flux exp(−T) plus independent Gaussian read noise of standard deviation 10 counts. Sparse clusters of corrupted pixels can carry additional signed log errors without a flag. The clean target P excludes the background, shift, detector response and noise. No labels, extra views or trained parameters will be supplied.

## Binary evaluation

There are 12 hidden protocols of 16 independent scans each. Let V and F be your returned projections and field. Use Euclidean norms over all entries. Let G concatenate the three arrays of unit-index forward differences along each volume axis, each omitting its final plane on that axis. There is no wrap or padding. Define R(U) as the exact supplied `embed(Model_mv(), dense, A_dense U)` on 24 ideal views at angles π(k+0.5)/24 for k = 0,…,23 with the same physical geometry. It uses zero-padded corner-aligned feature queries and the first codebook entry attaining the minimum computed distance. The fixed code defines float32 feature arithmetic. The difference of responses is evaluated after conversion to float64. All other scoring uses float64. All denominators are positive.

| Error per scan | Formula using norm ‖·‖ | Overall mean ceiling | Group mean ceiling |
|---|---|---:|---:|
| Registered views | ‖V − P‖ / ‖P‖ | 0.132 | 0.154 |
| Attenuation | ‖F − H‖ / ‖H‖ | 0.210 | 0.237 |
| Boundary detail | ‖G(F − H)‖ / ‖G(H)‖ | 0.340 | 0.369 |
| Spurious enhancement | ‖F restricted to H < 0.0003‖ / ‖H‖ | 0.078 | 0.096 |
| Dense feature error | ‖R(F) − R(H)‖ / ‖R(H)‖ | 0.066 | 0.0715 |

For each column of errors, average the 16 ratios per protocol, then take the unweighted arithmetic mean of the 12 protocol means. For the first four rows, each of the 12 protocols is a group. For dense feature error, group by input view count instead. Each of 6, 8 and 10 views has four protocols, so this group mean averages 64 ratios. Each overall mean and every applicable group mean must be at or below its ceiling, without rounding or tolerance. Grading is binary. Any missing stage, invalid array, change to protected code, exception, timeout or failed ceiling earns zero.
