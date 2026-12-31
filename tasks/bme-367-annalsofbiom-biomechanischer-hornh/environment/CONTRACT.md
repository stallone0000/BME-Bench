# Corneal shell and indentation assay

For research and education only. All specimens are synthetic. Estimates describe this bench model and have no clinical decision use.

## Submission and execution

Implement `func Identify(m *cornea.Model, b Batch) []Estimate` in `sim/ni.go`. The grader takes that changed source file and any additional regular `.go` or `.py` files directly under `sim/`. Leave `sim/types.go`, the driver, module definition and other packages unchanged. These are supplied from a clean build snapshot. Preserve the existing mechanics and standard indentation calibration. A separate program in the workspace is ignored. Use the supplied model. The Go driver calls `cornea.Build` and passes the resulting prestressed shell to your function.

Each regime runs once as a fresh process from the module root with two CPU cores, no network and no cgo. The module builds with `go build -o probe .` and the installed toolchain. Python 3 helpers in `sim/` may use the image's installed packages. Submission execution has ordinary unprivileged file access and a writable /tmp. Use only supplied inputs, your source and runtime libraries. Work deterministically and keep peak memory within 3 GiB. Build and each regime have separate 90 s limits, with 600 s total including verification. Return only through the function. The driver owns standard input and standard output. Its single encoded answer must fit in 2,000,000 bytes. The public smoke is a shape check with dummy depths.

## Acquisition

Types and array order are in `sim/types.go`. All indices below are zero based. Each hidden batch contains 768 independent replicas sharing a calibrated macroscopic shell. Each replica has its own probe site and unknown contact properties. There is no spatial continuity requirement between replicas and no contact feedback onto the macroscopic model. All records are available together.

* `Config` gives the reference eye in the units of `cornea/config.go`. D denotes diopters, Um micrometres, Mm millimetres, Deg degrees, Y years. Eye pressure is in mmHg. The cone and swelling fields are interpreted by `cornea.Build`. Zero-valued omitted fields have their Go defaults. The mesh has 9 rings and 20 meridians. The outer rim is fixed or radially sliding as specified. The geometry is measured at 15 mmHg.
* `X,Y` are probe centre coordinates in mm on the projected undeformed mesh, origin at the polar centre, +x right and +y superior as seen from the front. Angles increase from +x toward +y. All sites lie within radius 2.5 mm. The depth channel increases into tissue, independently of the shell z coordinate.
* `Pressure` has five chamber pressures in [3,45] mmHg. Positions 0 through 3 correspond to observed records in array order. Position 4 is the unobserved challenge, anywhere in that interval. Each state is a static equilibrium of the same reference shell with only the internal pressure changed. No external loads, pressure-volume coupling or transient shell memory. The reference state at each pressure is the equilibrium reached from the original `m.X` using the supplied solver's 40-iteration, 1e-7 relative residual convention. Pressure conversion uses `cornea.MMHG`.
* `Force[j][i]` is the known absolute force in µN. It is shared across replicas within the batch. `Depth[j][i]` is a measured depth in µm for the corresponding replica. Both arrays have shape 4 × 192. Every record starts unloaded, at zero depth with fully relaxed memory at time zero. Index i denotes the end of second i+1. The force samples are positive, nondecreasing, at most 450 µN, and may include multiple ramps and plateaus. There is no interpolation, time shift, padding or continuation between records. A depth of exactly −999 denotes a missing observation. The corresponding load step still occurred.
* Observation errors are additive in depth. Each readout can have its own constant zero error, linear drift, a persistent abrupt change of zero, transient bursts, isolated spikes, sparse losses and a continuous gap. Typical point noise is a few hundredths of a micrometre and varies with time. Zero errors can be of order 1 µm and shifts of order tenths of a µm. Finite negative readings are allowed. Force and pressure are exact. There are no corrupted observations in the target properties or challenge response.

## Required physical quantities

Return one `Estimate` per sample in the original order, including ties in site coordinates. All entries must be finite real numbers.

1. `T` contains five strictly positive membrane resultants in N/mm, in input pressure order. Each is the arithmetic mean of `Model.Tension` on triangles with original planar centroid strictly less than 0.7 mm from the site, as defined by `apexTension`. No area weighting or deformed-coordinate selection. Every site has support. Absolute tolerance is 1e-9 N/mm at every entry.
2. `Local` in [7,21] kPa and `Membrane` in [42,104] kPa are equilibrium scales. `Fast` in [7,27] s and `Slow` in [48,156] s are the local and membrane relaxation times respectively. Bounds are inclusive. The four properties are constant across the five pressures of one replica. They can vary independently throughout the stated ranges.
3. The clean depth observable uses the two parallel components of `sim/ni.go` with radius 0.5 mm. The local component has equilibrium modulus Local and relative relaxing amplitude 2.232. The other has equilibrium modulus Membrane × (T / 0.01 N/mm)^0.5273 and amplitude 1.193. The contact law is exactly the discrete law inside `indentVE` with the measured end-of-step force replacing the standard load schedule, a one-second step, and all 192 steps retained. Its internal units are N, mm, MPa and s. The depth is the two-thirds power of its internal displacement variable in mm. There is no additional modulus conversion for Poisson ratio.
4. `EHZ` in kPa and `CIT` in percent are the standardized response at the fifth pressure **for the properties you return**. The supplied `indentVE` defines this independent, initially relaxed test. It uses a 5 µN/s ramp sampled every 0.25 s through the first sample reaching or exceeding 25 µm, then 90 s at that force. The modulus fit includes both 10% and 98% force boundaries. Creep is 100 times the depth gained during the hold divided by final depth. The verifier independently recomputes both outputs with its own tensions. Absolute differences must be at most 1e-6 in their respective units. Require 0 < EHZ < 500 and 0 < CIT < 100.

## Acceptance

All structural, execution and physical checks must hold for every sample. The six scores compare the submitted properties and their independently replayed challenge response to the uncorrupted phantom equivalents. For Local, Membrane, Fast, Slow and EHZ the individual loss is `100 * abs(ln(estimate / truth))` using the natural logarithm. For CIT it is `abs(estimate - truth)` in percentage points. Each regime score is the arithmetic mean of individual losses for that axis. Pooled scores are the unweighted arithmetic means of the twelve regime scores. Compare without rounding. Reward is 1 only if every pooled score and every regime score is at or below its respective ceiling and all checks pass. Otherwise reward is 0.

| Axis | Pooled ceiling | Each regime ceiling |
|---|---:|---:|
| Local | 3.43 | 4.02 |
| Membrane | 0.86 | 1.07 |
| Fast | 5.70 | 6.78 |
| Slow | 3.67 | 4.32 |
| EHZ | 0.472 | 0.606 |
| CIT | 0.165 | 0.225 |
