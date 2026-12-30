# Embedded suture calibration

## Submission

Work in `/workspace`. Implement these three extension points in place.

| File | Required definition |
|---|---|
| `core/constitutive_models.h` | `computeStress` for one material point |
| `core/mpm_rigid_contact.h` | `resolveRigidCollision` for the two tools and the entire active grid |
| `identify.cpp` | `identify` for one calibration record |

Retain the supplied elastic and rigid utilities and the rest of the host. Only these three regular files (up to 256 KiB each) are collected as edits. Fixed sources and build script are checked by digest. The grader compiles a fresh executable with the supplied build flags and replaces the empty observer with a physics check. No other executables, files or generated assets are used. No alternate driver, stored answers, test access, modifications of const inputs, I/O from extensions or changes to the measurement path. Use deterministic, single-process C++17. Eigen headers are available. Run `./build.sh` to build or `./smoke.sh` to exercise the interface.

The C++ types in `api.h` are the submission interface. The driver handles serialization. Each fit and replay runs in a fresh process with only its input and the static executable. The process has 768 MiB of address space, a 2 MiB limit per output stream and 30 seconds per invocation. Compilation has 160 seconds and the whole verification has 600 seconds. No timing metric. Exceptions, failed builds, invalid shapes, nonfinite outputs, timeouts or broken invariants fail the task.

## Physical conventions

All XYZ vectors use a right-handed world frame. Units are mm, ms, mg, radians and kPa. Linear impulse is in mg mm/ms and moment of impulse in mg mm²/ms. The nine-scalar matrix constructor takes columns. `M(i,j)` indexes row then column. `V` has three physical components. The fourth lane of position-mass and grid storage is mass.

Each Program is an independent experiment. Its h is the grid spacing, dt the frame duration and tau the relaxation time. The 16³ grid has origin zero and x-fast indexing. Each Seed gives reference position, mass, reference volume and region 0–3. Particles start at rest with identity deformation gradient F, zero affine velocity and zero material memory. There is no gravity. The host owns the transfers, grid reset, advection and deformation update. `simulate(program,p)` is available to your code. It uses your two core operators. The fixed source is authoritative for spatial interpolation and the geometry queries.

Each frame gives tracked poses and unconstrained velocities at the current sample. The needle is body 0, a finite XZ arc around its center with radius in mm and angular bounds measured from +X toward +Z. Body 1 is a driven span with five world-space vertices, represented by one effective rigid body. Each Body has a world center, mass, positive world-diagonal inertia and free linear and angular velocities about the center. The drive supplies new states each frame. Tissue history persists throughout the maneuver. Interactions within a frame affect both tools and the tissue. Frame k starts at k·dt with k starting at zero. Row k contains this step’s reactions and gathered marker velocities at its end. The next pose and free twist are prescribed independently of these reactions. All calibration samples may be used together.

Grid node (i,j,l) is at h times that index triple. The transfer stencil starts at floor(position/h − 0.5) per coordinate and spans three nodes per dimension. Off-grid contributions are skipped without padding or renormalization. Nodes below 1e-7 mg are zeroed. Contact excludes the support radius itself. The arc includes both angular bounds and excludes projections beyond them. Strand projections use the closest clamped segment, with the first segment winning exact ties. A closest point within squared distance strictly below 1.1920929e-7 mm² of either outermost tip is excluded. An excluded projection has zero resistance. No extrapolation or wraparound applies.

## Specimen

Return a finite Params array in the inclusive box below. One vector applies to both experiments for that specimen.

| Indices | Meaning | Range per entry |
|---|---|---|
| 0–3 | instantaneous shear modulus by region, kPa | 1 to 4 |
| 4–5 | relaxing fraction for regions {0,1} and {2,3} respectively | 0.10 to 0.72 |
| 6–7 | contact support radius in grid spacings by body | 1.18 to 1.98 |
| 8–9 | axial to transverse resistance ratio by body | 0.025 to 0.36 |

**Material response.** The return value is the current Kirchhoff stress in world axes. Its instantaneous part is the supplied elastic response at the current F, with Lamé lambda equal to three times mu. The relaxing part subtracts the specified fraction of the incoming memory tensor. Memory represents a fading history of the instantaneous non-volumetric branch (the supplied response with lambda zero). On return, the new memory must contain the incoming history with weight `retention` and the present branch with the complementary weight. The host supplies the one-frame exponential retention for tau. Use a separate history for each particle, with no rotation or projection of this empirical history variable. The operator is called once per particle per frame, before scatter.

**Embedded contact.** The output is a pre-sized vector with one pair of impulses per Site in input order, each applied **to tissue**. Site.v is pre-contact nodal velocity. Site.mass is nodal mass. For each body, arm points from center to node, tangent is the local axial unit vector for an active contact, resistance is the dimensionless transverse coefficient including support attenuation, and drag is the axial ratio. A zero resistance requires zero impulse (norm at most 1e-8). The tools are embedded. Both directions of transverse loading count. A node can interact with both tools.

The required impulse field obeys all of the following simultaneous conditions.

* Final velocity changes obey linear impulse balance at each node and on each tool. The tool receives the opposite impulses from all its nodes. Angular momentum changes by the corresponding moments about its center, with the supplied inertia. Each final tool velocity at a node includes the angular contribution there.
* The relative velocity for a pair is the **final** tool velocity at the node minus the **final** nodal velocity. The required impulse per unit nodal mass has transverse component equal to the transverse relative velocity times resistance. The axial component equals the axial relative velocity times resistance times drag. Use orthogonal components along and perpendicular to the tangent. There is no separate impact, friction cap or positional correction.
* For each pair the Euclidean discrepancy between submitted impulse per unit mass and this physical requirement must be at most 0.0002 mm/ms. This is checked on every call, including simulations during fitting. The observer recovers both final tool twists from the impulses. The host accumulates reactions and updates the node velocities.

A simulated particle must remain inside [1.5h,13.5h] on each axis with 0 < det(F) < 4 at every step. In scored replays every determinant must also remain in [0.65,1.45]. These are numerical limits for this phantom.

## Measurements

`identify(const Record&)` receives a calibration Program, samples and sigma. Trace.rows and samples are indexed by frame then scalar channel. For M markers there are 12+3M channels in this order.

* Needle reaction impulse XYZ and moment of impulse XYZ about the needle center.
* Thread reaction impulse XYZ and moment of impulse XYZ about its center.
* Post-transfer particle velocities XYZ, in Program.markers order. Marker indices are zero-based Seed indices.

Sigma gives nominal independent noise standard deviations by scalar channel in the channel's units. A missing vector has all components NaN. Each six-component tool stream has its own fixed integer delay d in [-2,2]. Sample k refers to physical row k-d. Out-of-range samples are missing. Each scalar tool channel also has an unknown additive affine drift in sample time. Marker samples are synchronous with the physical row and share an unknown additive 3-D registration velocity at each frame. Nominal errors are Gaussian. Gross errors include intermittent gain compression and pickup on a whole tool reading, preferentially under load, and individual marker vectors contaminated by slower background motion and large tracking errors. Missing intervals and gross errors are distinct. No corruption flags beyond missingness are supplied.

### Calibration acquisition envelope

Each calibration has 24 distinct markers, six per region, and T = 48, 52 or 56 frames. Each duration occurs four times. In the twelve records the four instrument settings r = 0, 1, 2, 3 each occur three times. With scale s = 0.8 + 0.12r, the standard deviations below apply to each component. These are absolute scales, independent of signal power.

| Channel | Sigma | Range |
|---|---:|---:|
| Linear impulse | 0.009s | 0.0072–0.01044 mg mm/ms |
| Moment of impulse | 0.032s | 0.0256–0.03712 mg mm²/ms |
| Marker velocity | 0.00085s | 0.00068–0.000986 mm/ms |

In addition to clock-edge loss each tool has one contiguous gap of 3–7 samples starting uniformly at an integer in [4,T−10]. All six channels are absent together. Each tool has exactly 9+r corrupted readings among the remaining samples. Load is the Euclidean norm of the clean delayed six-vector divided componentwise by its sigmas before taking the norm. Corrupted samples are those with the largest loads after multiplication by independent uniform factors in [0.5,1.5], later sample first on ties. Each has one gain uniform in [0.52,0.87] on the clean signal and independent Gaussian pickup with a shared standard deviation uniform in [3,12] sigma units. Drift in sigma units has independent uniform intercept in [−7,7] and slope in [−6,6] at normalized sample time 2k/(T−1)−1.

Each frame loses 4–9 markers, cycling through these counts in increasing order with wraparound from a record-specific starting count. Independently, 5, 6 or 7 of all 24 markers are affected by background lock per frame for T of 48, 52 or 56 respectively. Both subsets are sampled uniformly without replacement within each subset. Only their visible members are measured. Each affected marker has one gain uniform in [0.2,0.65] on its clean velocity and independent Gaussian tracking errors with a shared scale uniform in [6,21] sigmas. Registration in sigma units starts at zero before frame zero. Each frame retains 65% of the previous offset and adds independent Gaussian innovations per coordinate with standard deviation 4, 7 or 10 respectively for these durations. All additive errors, including independent unit-normal noise in sigma units, follow the gains. Gaussian additions are zero mean before drift and registration. There is no padding or interpolation of missing data. These distributions describe acquisition before selection of physically informative specimens.

Scored programs have 400–900 particles, 24 markers, 36–80 frames, h in [1,1.6], dt in [0.04,0.08], tau in [0.2,1.5], masses of tools in [5,60] and inertia components in [5,1000]. Free speed is below 1 mm/ms and angular speed below 0.3 rad/ms. All four tissue regions are populated. Data are synthetic and fixed. Fitting has no access to the second maneuver. Its geometry and drive can differ even on the same specimen.

## Local driver format

Whitespace-separated decimal numbers. A Program starts with particle count, marker count, frame count, h, dt, tau. Each particle has XYZ, mass, volume, region. The marker indices follow. For each frame there are two Body records (center XYZ, mass, inertia XYZ, free linear XYZ, free angular XYZ), then radius, start angle, end angle, and five XYZ vertices.

* `./bench fit` reads a Program followed by sigma and the sample matrix in row order. The driver maps -999 to NaN in samples. Output is ten parameters.
* `./bench` reads a Program followed by ten parameters. Output is minimum and maximum determinant including initialization, all Trace.rows, then for each particle its final XYZ and nine entries of F in row order. Floats are printed with ten significant digits. Extension code should never print.

## Scoring

Twelve hidden specimens each have a calibration and an independent clean replay. The grader checks the entire replay output at the box midpoint against the nominal clean trace, with componentwise absolute tolerance 0.0003 plus 0.00002 times absolute target. It also runs the replay with the returned parameters and scores against the clean trace at the true specimen parameters.

Define RMS as the square root of the arithmetic mean of squared scalar entries. For parameter errors divide each signed estimate error by that parameter's box width before taking RMS. Relative errors are RMS(prediction minus truth) divided by RMS(truth), using all entries together. All reference denominators are positive. For deformation the compared fields are final F minus identity, including every entry and particle. Reactions and marker velocities include every replay frame, both bodies or all markers, and all three coordinates. There is no sensor noise, bias or delay on replay.

Every column limit is inclusive. The pooled score for each axis is the arithmetic mean of its twelve specimen scores. Every individual specimen must also meet the single-specimen limit on every axis. Reward is 1 only when all checks pass, otherwise 0.

| Error | Pooled limit | Single-specimen limit |
|---|---:|---:|
| Tissue parameter RMS, indices 0–5 | 0.01405 | 0.0256 |
| Interface parameter RMS, indices 6–9 | 0.00205 | 0.00575 |
| Relative linear impulse error | 0.000955 | 0.00270 |
| Relative moment of impulse error | 0.00121 | 0.00378 |
| Relative marker velocity error | 0.00271 | 0.00685 |
| Relative deformation error | 0.00720 | 0.01375 |
