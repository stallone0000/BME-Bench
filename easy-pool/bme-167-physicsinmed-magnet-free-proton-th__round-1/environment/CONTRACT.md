# Controller and dosimetry contract

## Integration

Replace each final indented `raise NotImplementedError` below with the method body. Everything through the preceding newline in each module must stay byte-identical. Additional helpers may follow in those same files. Leave all other workspace files unchanged, including this contract, the worker, both calibration files and smoke script. No sitecustomize.py, usercustomize.py or .pth hooks. Each case runs in a fresh Python process using only these workspace files and the installed environment. No persistent state, external files, network, GPU or access to the evaluation harness. Do not patch the driver, provided methods or interpreter. Treat inputs as read-only. Use deterministic computation. CPU allocation is two cores, with a 3 GiB working memory ceiling. The entire verifier has 600 seconds including replay. Each planning worker and the scaled optimizer probe have a 60 second limit. The 3072 MiB limit applies to peak planning worker RSS. The smoke test, read-only input check and small physics checks each have 30 seconds. Each transport calibration probe has 25 seconds. The worker uses single-threaded BLAS.

1. `TimeCalculation/SVB.py` — `OrderPoints_SVB.get_time_point(case)` returns a flat sequence of K existing `Point` objects in the order defined below.
2. `Simulations/SimuPT.py` — `Environment.breath_shift(case, points)` returns a real numeric array `beams[S,K,V]` in Gy per unit weight. Use the provided calibration and `generate_beam` kernel. Every candidate column is audited, including unused alternatives.
3. `WeightOptimisation/Optimisation.py` — `Optimisation.otimizing_weights(case, beams)` (spelling as given) returns `(ids,w)`, two length-N arrays. Use integer global column indices and real weights. The supplied worker accumulates dose and calls the fixed `hard_radiation_criterion`.

All outputs must be finite. The checker converts real results to binary64. Maximum absolute errors allowed are 1e-9 for point fields, 2e-7 Gy for unit columns, 2e-6 Gy for total dose and 1e-8 in each report field relative to the worker's own accumulated dose. No rounding or tolerance applies to schedule legality or performance limits. Plan ties are unrestricted. Repeated runs on identical inputs must agree within 1e-12 absolute difference on every output.

The simulator must use the instance’s generate_beam for dose and respond to changes in the supplied tables. One calibration probe multiplies lookup_ID by 1.37 and the returned kernel dose by 0.91. A separate probe multiplies HU_to_RSP[:,1] by 1.04. The same unit-column tolerance applies. The optimizer must use the supplied columns, including when a common calibration factor scales them. In a separate integration check with all columns multiplied by 2.5, the final mean target dose across all scenarios and target sites must lie in [9, 11] Gy. The slot and quantized weight requirements still apply. The performance limits below apply to the unscaled acceptance cases.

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
| loss | N × R | Positive range-shifter heat deposited per unit weight, in normalized heat units |

All input entries are finite. Voxels, labels, stages and incidence entries are integers. Sizes are positive, N ≤ 160, G ≤ 6, R ≤ 8, S ≤ 6, L between 2 and 256, V ≤ 500, K = N G R ≤ 4200. All three labels occur. Each listed voxel has equal weight within its label. There is no dose objective on unlisted sites. Beam direction is +z. CT index (i,j,k) has center (−40+2i, −30+2j, k) mm. All scored coordinates are on this grid with 1 ≤ z ≤ 98. The z origin is the first sampled entrance plane. The plane z=34 is fixed and z=35 is mobile. Scored sites exclude both interface planes (z=34 and z=35). The fixed region may contain a wedge with spatially varying stopping power.

## Respiratory feedback and reservations

The three passes rescan the target. At each pass the distinct sets of scenarios with live[:,i] equal to one partition the scenario ensemble. Pass 0 has a single set. Each subsequent partition refines the previous one. The current set is the feedback available before that pass. Slots for the same observation occur just once in the input and take one common decision for all paths through them. No independent adjustment for a hidden scenario, splitting across alternatives, transferring fluence between sibling branches or additional pulses is permitted. All acceptance paths have all three passes. Small interface and physics probes may consist of pass 0 alone. Only acceptance cases have performance limits.

On path s, execute exactly the rows i with live[s,i] = 1 in increasing i order. Pass indices are nondecreasing along each path. Clock origins are nonnegative and successive origins on that path differ by at least clock[-1]. Mutually exclusive branches may overlap in absolute time. Couch travel, settling and initial range reset are included in the reservations. Local trigger and switching times are independent of previous choices. Dose and heat persist across passes.

For slot i, gate g, range r the global column is `(i*G+g)*R+r`. Input order controls numbering even at ties. Its Point has x,y from couch, z equal to the range (water mm), t equal to trigger plus delay (start of exposure in ms), and `sections` equal to i (constructor keyword `section`). The remaining fields are unused. All dwell durations are nonnegative. All local start and end times lie in the closed clock domain. Each `ids[i]` must belong to slot i. Each `w[i]` is integrated fluence, with no additional duration factor. It must equal q/8 for an integer q from 0 through 20. A zero pulse still requires a valid id. Return one length-N schedule and weight vector for the entire tree. The Point time is local and excludes origin.

### Range-shifter heat

Use the lumped pulse model. On each path initialize heat H and previous absolute time u to zero. At every executed slot with selected range index r and local Point time t, the absolute pulse end is e = origin[i] + t + dwell[i]. Update

    H = H exp(−(e − u) / 28000) + loss[i,r] w[i]
    u = e

The time constant is in ms. Cooling is continuous between deposits. Deposit the entire load at pulse end. There is no heat reset, sharing between mutually exclusive slots, clipping, extra waiting or change in the unit dose kernel due to heat. The peak interlock applies after every update, including the last pulse.

## Unit column definition

Motion between clock samples is linear. At an exact knot use that knot, including the final sample. No phase wrapping, shifts in y or z, extrapolated motion, temporal filtering or integer rounding. The specified exposure has three samples at start, midpoint and end, with respective fractions 1/6, 4/6 and 1/6 of the integrated fluence.

At a sample the material centered at (x,y,z) is at (X,y,z), where X equals x in fixed tissue and x plus the signed displacement in mobile tissue. The nozzle axis does not move with the liver. Dose is reported at the original material center. Spatial coordinates and table ranges remain continuous.

Stopping power is dimensionless. `Environment.HU_to_RSP` columns are HU **plus 1000** and relative stopping power. Values at CT centers use linear interpolation with endpoint clamping. Spatial interpolation acts on stopping power. The water depth of the scored material is the sum of the 1 mm layers from 0 **through z inclusive** on the ray parallel to +z at (X,y). In a fixed layer the corresponding CT x coordinate is X. In a mobile layer it is X minus that same displacement. Fractional x uses linear interpolation between adjacent grid centers with nearest-edge extension. At or beyond either endpoint (−40 or +40 mm), the CT sample equals that endpoint’s value. The lateral beam profile still uses the actual world X, even outside the CT. No y or z interpolation is needed. The volume factor is the centered z difference of these cumulative ray depths at z+1 and z−1 divided by 2 mm, holding the world ray fixed. The lateral translation has unit volume factor.

The existing kernel defines the lateral profile and absolute normalization. Its mesh attributes are the world sampling coordinates X,y and the cumulative water depth in mm. Its x and y arguments are the stationary beam axis. The z argument is a depth offset placing table index 194 at the requested range, i.e. 194 minus the range in mm. Row j of `Simulations/beam.dat` gives the integral and width at j water mm, from j=0. Both use linear interpolation with endpoint clamping. Unit integrated weight corresponds to kernel intensity 2000 before exposure fractions and the local volume factor. Each contribution includes both factors exactly once. The unit column calculation ignores live. Even counterfactual scenario-slot pairs have supplied traces and require full physical columns. The cumulative dose after pass p at site v in scenario s is

    C[p,s,v] = sum over i with stage[i] ≤ p of live[s,i] w[i] beams[s,ids[i],v].

Each update adds dose irreversibly in the same material frame. The worker reports C[2]. No spatial truncation, subsequent normalization, tissue masking or further interpolation is part of this definition.

## Binary acceptance

Every check must pass. There are six regimes with two acceptance phantoms each. All dose statistics and heat histories are computed by independent binary64 replay of the submitted decisions. RMS means square root of the arithmetic mean of squared entries over all indicated indices, including zero entries. T is final target dose C[2] restricted to label 0. B is final distal dose C[2] restricted to label 1. Both include every scenario. For each statistic the pooled ceiling applies to the arithmetic mean of the twelve case values. In each regime the worst of its two case values must also meet the regime ceiling. Equality passes.

| Statistic | Case value | Pooled ceiling | Regime maximum |
| --- | --- | ---: | ---: |
| Target (Gy) | RMS of T − 10 | 0.560 | 0.570 |
| Motion (Gy) | RMS of T minus its per-site mean over all scenarios | 0.125 | 0.131 |
| Distal (Gy) | RMS of B | 5.78 | 5.95 |
| Interim (Gy) | RMS of C[p,s,v] − 10(p+1)/3 jointly over p in {0,1}, all scenarios and target sites | 0.520 | 0.550 |
| Heat | Maximum H over all paths and all executed pulse ends | 3.31 | 3.41 |

The following safety limits apply to the final dose of **every scenario of every case**.

* No target voxel may exceed 13.8 Gy. No entrance voxel may exceed 12.9 Gy. No distal voxel may exceed 10.4 Gy.
* D95 must be at least 7.5 Gy. For M target sites this is the value at zero-based index floor(0.95 M) in descending dose order, without interpolation. Equal doses are interchangeable.
* V95 must be at least 65 percent. This is 100 times the fraction of target sites receiving at least 9.5 Gy, including equality.

The fixed report fields are V95 in percent, D95 in Gy, maximum target dose as a percent of 10 Gy and maximum over both non-target labels in Gy. These limits apply only to this simulation. The tiny smoke case checks the interface only.
