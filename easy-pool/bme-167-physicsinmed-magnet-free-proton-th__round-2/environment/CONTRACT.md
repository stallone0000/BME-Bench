# Controller and dosimetry contract

## Integration

Replace each final indented `raise NotImplementedError` below with the method body. Everything through the preceding newline in each module must stay byte-identical. Additional helpers may follow in those same files. Leave all other workspace files unchanged, including this contract, the worker, both calibration files and smoke script. No sitecustomize.py, usercustomize.py or .pth hooks. Each case runs in a fresh Python process using only these workspace files and the installed environment. No persistent state, external files, network, GPU or access to the evaluation harness. Do not patch the driver, provided methods or interpreter. Treat inputs as read-only. Use deterministic computation. CPU allocation is two cores, with a 3 GiB working memory ceiling. The entire verifier has 600 seconds including replay. Each planning worker and the scaled optimizer probe have a 60 second limit. The 3072 MiB limit applies to peak planning worker RSS. The smoke test, read-only input check and small physics checks each have 30 seconds. Each transport calibration probe has 25 seconds. The worker uses single-threaded BLAS.

1. `TimeCalculation/SVB.py` — `OrderPoints_SVB.get_time_point(case)` returns a flat sequence of K existing `Point` objects in the order defined below.
2. `Simulations/SimuPT.py` — `Environment.breath_shift(case, points)` returns a real numeric array `beams[S,K,V]` in Gy per unit transmitted fluence. Use the provided calibration and `generate_beam` kernel. Every candidate column is audited, including unused alternatives.
3. `WeightOptimisation/Optimisation.py` — `Optimisation.otimizing_weights(case, beams)` (spelling as given) returns `(ids,w)`, two length-N arrays. Use integer global column indices and real weights. The supplied worker accumulates dose and calls the fixed `hard_radiation_criterion`.

All outputs must be finite. The checker converts real results to binary64. Maximum absolute errors allowed are 1e-9 for point fields, 2e-7 Gy for unit columns, 2e-6 Gy for total dose and 1e-8 in each report field relative to the worker's own accumulated dose. No rounding or tolerance applies to schedule legality or performance limits. Plan ties are unrestricted. Repeated runs on identical inputs must agree within 1e-12 absolute difference on every output.

The simulator must use the instance’s generate_beam for dose and respond to changes in the supplied tables. One calibration probe multiplies lookup_ID by 1.37 and the returned kernel dose by 0.91. A separate probe multiplies HU_to_RSP[:,1] by 1.04. The same unit-column tolerance applies. The optimizer must use the supplied columns, including when a common calibration factor scales them. In a separate integration check with all columns multiplied by 2.5, the final mean target dose across all scenarios and target sites must lie in [9, 11] Gy. This check uses the same heat-dependent transmission, slot ownership and quantized weights. Only the twelve acceptance cases are checked for charge feasibility. The performance limits below apply to the unscaled acceptance cases.

## Inputs and frames

Each case is a dictionary of NumPy arrays. Lengths come from shapes. All indices are zero-based. The inputs describe an offline planning problem. All scenarios are available at once and equally weighted. The input specifies alternative feedback histories. Only the reported history can affect a delivered decision. No access to the realized scenario index is available to the controller.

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
| stage | N | Pass index, 0, 1 or 2 |
| live | S × N | Integer incidence, 1 if the slot executes on that path and 0 otherwise |
| origin | N | Start of the local clock in absolute ms |
| loss | N × R | Positive shifter heat deposited per unit **incident** fluence, in normalized heat units |
| beta | N × R | Transmission coefficient per heat unit, in [0, 0.35] |
| fill | N | Integer number of incident charge packets injected before the reservation |
| capacity | 1 | Positive integer packet capacity |

All input entries are finite. Voxels, labels, stages and incidence entries are integers. Sizes are positive, N ≤ 160, G ≤ 6, R ≤ 8, S ≤ 6, L between 2 and 256, V ≤ 500, K = N G R ≤ 4200. All three labels occur. Each listed voxel has equal weight within its label. There is no dose objective on unlisted sites. Beam direction is +z. CT index (i,j,k) has center (−40+2i, −30+2j, k) mm. All scored coordinates are on this grid with 1 ≤ z ≤ 98. The z origin is the first sampled entrance plane. The plane z=34 is fixed and z=35 is mobile. Scored sites exclude both interface planes (z=34 and z=35). The fixed region may contain a wedge with spatially varying stopping power.

## Respiratory feedback and reservations

The three passes rescan the target. At each pass the distinct sets of scenarios with live[:,i] equal to one partition the scenario ensemble. Pass 0 has a single set. Each subsequent partition refines the previous one. The current set is the feedback available before that pass. Slots for the same observation occur just once in the input and take one common decision for all paths through them. No independent adjustment for a hidden scenario, splitting across alternatives, transferring fluence between sibling branches or additional pulses is permitted. All acceptance paths have all three passes. Small interface and physics probes may stop after pass 0 or pass 1. The scaled optimizer probe has its own dose check as specified above.

On path s, execute exactly the rows i with live[s,i] = 1 in increasing i order. Pass indices are nondecreasing along each path. Clock origins are nonnegative and successive origins on that path differ by at least clock[-1]. Mutually exclusive branches may overlap in absolute time. Couch travel, settling and initial range reset are included in the reservations. Local trigger and switching times are independent of previous choices. Dose, heat and unspent charge persist across passes.

For slot i, gate g, range r the global column is `(i*G+g)*R+r`. Input order controls numbering even at ties. Its Point has x,y from couch, z equal to the range (water mm), t equal to trigger plus delay (start of exposure in ms), and `sections` equal to i (constructor keyword `section`). The remaining fields are unused. All dwell durations are nonnegative. All local start and end times lie in the closed clock domain. Each `ids[i]` must belong to slot i. Each `w[i]` is integrated incident fluence, with no additional duration factor. It must equal q/8 for an integer q from 0 through 20. A zero pulse still requires a valid id. Return one length-N schedule and weight vector for the entire tree. The Point time is local and excludes origin.

### Charge, heat and transmitted fluence

Start **each path** with integer charge Q = 0, heat H = 0 and previous deposition time u = 0. At each live slot perform the following physical updates in order, even if q = 0. Skip all updates at absent slots. Each path through a shared reservation inherits the same history up to and including that reservation.

1. Add fill[i] to Q. The new value must be at most capacity[0] **before extraction**. Subtract q = 8 w[i] from Q. The result must be nonnegative. Charge is measured in packets, each worth 1/8 incident fluence unit. Injections are nonnegative and at most capacity[0]. On a path, only the first executed reservation of each pass may have a positive injection. Injections may differ between observations. After the last live slot Q must equal **exactly zero**. There is no dumping, borrowing, clipping, inter-path transfer or unlisted refill.
2. For selected range index r and local Point time t, the absolute pulse end in ms is e = origin[i] + t + dwell[i]. Cooling, transmission and loading obey

        h = H exp(−(e − u) / 28000)
        F[s,i] = w[i] exp(−beta[i,r] h)
        H = h + loss[i,r] w[i]
        u = e

   Here h is the residual heat just before the lumped deposit. The calibrated transmission applies to the entire pulse. Only F reaches the phantom. The remainder is lost upstream with no return to the source. The calibrated heat load is proportional to incident fluence. The heat peak includes **every** post-deposit H, including the final one. No resets, extra waiting, or further transmission factors apply. Define F = 0 at absent slots.

These are prescribed simulation laws. Heat changes the normalization of delivered dose. It leaves the Point fields and unit columns unchanged. Neither timing nor transport receives a realized path.

## Unit column definition

Motion between clock samples is linear. At an exact knot use that knot, including the final sample. No phase wrapping, shifts in y or z, extrapolated motion, temporal filtering or integer rounding. The specified exposure has three samples at start, midpoint and end, with respective fractions 1/6, 4/6 and 1/6 of the integrated fluence.

At a sample the material centered at (x,y,z) is at (X,y,z), where X equals x in fixed tissue and x plus the signed displacement in mobile tissue. The nozzle axis does not move with the liver. Dose is reported at the original material center. Spatial coordinates and table ranges remain continuous.

Stopping power is dimensionless. `Environment.HU_to_RSP` columns are HU **plus 1000** and relative stopping power. Values at CT centers use linear interpolation with endpoint clamping. Spatial interpolation acts on stopping power. The water depth of the scored material is the sum of the 1 mm layers from 0 **through z inclusive** on the ray parallel to +z at (X,y). In a fixed layer the corresponding CT x coordinate is X. In a mobile layer it is X minus that same displacement. Fractional x uses linear interpolation between adjacent grid centers with nearest-edge extension. At or beyond either endpoint (−40 or +40 mm), the CT sample equals that endpoint’s value. The lateral beam profile still uses the actual world X, even outside the CT. No y or z interpolation is needed. The volume factor is the centered z difference of these cumulative ray depths at z+1 and z−1 divided by 2 mm, holding the world ray fixed. The lateral translation has unit volume factor.

The existing kernel defines the lateral profile and absolute normalization. Its mesh attributes are the world sampling coordinates X,y and the cumulative water depth in mm. Its x and y arguments are the stationary beam axis. The z argument is a depth offset placing table index 194 at the requested range, i.e. 194 minus the range in mm. Row j of `Simulations/beam.dat` gives the integral and width at j water mm, from j=0. Both use linear interpolation with endpoint clamping. Unit transmitted fluence corresponds to kernel intensity 2000 before exposure fractions and the local volume factor. For table integral I and width σ at cumulative depth plus the offset, the sample contribution is

    2000 × fraction × volume_factor × I / (2πσ²)
        × exp(−((X − couch[i,0])² + (y − couch[i,1])²)/(2σ²)).

Sum the three contributions. The unit column calculation ignores live. Even counterfactual scenario-slot pairs have supplied traces and require full physical columns. The cumulative dose after pass p at site v in scenario s is

    C[p,s,v] = sum over i with stage[i] ≤ p of F[s,i] beams[s,ids[i],v].

Each update adds dose irreversibly in the same material frame. The worker reports C[2]. No spatial truncation, subsequent normalization, tissue masking or further interpolation is part of this definition.

## Binary acceptance

The reward is 1.0 if every check passes and 0.0 otherwise. Each acceptance path must satisfy the charge rules, even if all dose and heat limits are met. There are six regimes with two acceptance phantoms each. All dose statistics, packet balances and heat histories are computed by independent binary64 replay of the submitted decisions. RMS means square root of the arithmetic mean of squared entries over all indicated indices, including zero entries. T is final target dose C[2] restricted to label 0. B is final distal dose C[2] restricted to label 1. Both include every scenario. For each statistic the pooled ceiling applies to the arithmetic mean of the twelve case values. In each regime the worst of its two case values must also meet the regime ceiling. Equality passes.

| Statistic | Case value | Pooled ceiling | Regime maximum |
| --- | --- | ---: | ---: |
| Target (Gy) | RMS of T − 10 | 0.475 | 0.494 |
| Motion (Gy) | RMS of T minus its per-site mean over all scenarios | 0.083 | 0.087 |
| Distal (Gy) | RMS of B | 4.82 | 5.02 |
| Interim (Gy) | RMS of C[p,s,v] − 10(p+1)/3 jointly over p in {0,1}, all scenarios and target sites | 0.387 | 0.402 |
| Heat | Maximum H over all paths and all executed pulse ends | 3.84 | 3.97 |

The following safety limits apply to the final dose of **every scenario of every case**.

* No target voxel may exceed 13.3 Gy. No entrance voxel may exceed 9.2 Gy. No distal voxel may exceed 9.85 Gy.
* D95 must be at least 7.65 Gy. For M target sites this is the value at zero-based index floor(0.95 M) in descending dose order, without interpolation. Equal doses are interchangeable.
* V95 must be at least 65 percent. This is 100 times the fraction of target sites receiving at least 9.5 Gy, including equality.

The fixed report fields are V95 in percent, D95 in Gy, maximum target dose as a percent of 10 Gy and maximum over both non-target labels in Gy. These limits apply only to this simulation. The tiny smoke case checks the interface only.
