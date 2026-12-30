# Suturing under irreversible damage, stick-slip yield and uncalibrated acquisition

## Submission

Work in `/workspace`. Implement these three extension points in place.

| File | Required definition |
|---|---|
| `core/constitutive_models.h` | `computeStress` for one material point |
| `core/mpm_rigid_contact.h` | `resolveRigidCollision` for the two tools and the entire active grid |
| `identify.cpp` | `identify` for one calibration record |

Retain the supplied elastic and rigid utilities and the rest of the host. Only these three regular files (up to 256 KiB each) are collected as edits. All other supplied workspace files are checked by digest. The grader compiles a fresh executable with the supplied build flags and replaces the empty observer with a physics check. No other executables, files or generated assets are used. No alternate driver, stored answers, test access, modifications of inputs (except for the specified outputs and material history), I/O from extensions or changes to the measurement path. Use deterministic, single-threaded, single-process C++17. Eigen headers are available. Run `./build.sh` to build or `./smoke.sh` to exercise the interface.

The C++ types in `api.h` are the submission interface. The driver handles serialization. Bounds and scores use the printed values. Along with returning `Params` (twelve entries), `identify` must fill the mutable outputs `data.phase` and `data.bank` on its `const Record` argument. They start with `T` copies of `0.25` and `T` zeros respectively. Leave exactly `T` finite fractional lags in `[0.02, 0.48]` and `T` integer states in `{0, 1, 2}`, both in exposure order. The schedules are scored through replay loads. Each fit and replay runs in a fresh process with only its input and the static executable. The process has 768 MiB of address space, a 2 MiB limit per output stream and 30 seconds per invocation. Compilation has 160 seconds, 3072 MiB address space and a 256 MiB file size limit. The grader has a 575-second deadline for its subprocesses and an outer limit of 580 seconds within the 600-second verification budget. No timing metric. Exceptions, failed builds, invalid shapes, nonfinite outputs, timeouts or broken invariants fail the task.

## Physical conventions

All XYZ vectors use a right-handed world frame. Units are mm, ms, mg, radians and kPa. Linear impulse is in mg mm/ms and moment of impulse in mg mm²/ms. The nine-scalar matrix constructor takes columns. `M(i,j)` indexes row then column. `V` has three physical components. The fourth lane of position-mass and grid storage is mass.

Each `Program` is an independent experiment. Its `h` is the grid spacing, `dt` the frame duration and `tau` the relaxation time. The 16³ grid has origin zero and x-fast indexing. Each `Seed` gives reference position, mass, reference volume and region 0–3. Particles start at rest with identity deformation gradient `F`, zero affine velocity, zero material memory and zero `peakStrain`. There is no gravity. The host owns the transfers, grid reset, advection and deformation update. For tensor product quadratic weights `w`, node minus particle displacement `d` and incoming affine velocity matrix `C`, scatter `w m` and `w (m v + (m C − 4 dt V₀ stress/h²) d)`, with `V₀` the reference volume. Divide grid momentum by mass before contact. From post-contact grid velocities `u` gather `v = Σ w u` and `C = (4/h²) Σ w u dᵀ`. Advance `x` by `dt v` and left multiply `F` by `I + dt C`. `simulate(program, p)` is available to your code. It uses your two core operators. The fixed source is authoritative for spatial interpolation and the geometry queries.

Each frame gives tracked poses and unconstrained velocities at the current sample. The needle is body 0, a finite XZ arc around its center with radius in mm and angular bounds measured from +X toward +Z. Body 1 is a driven span with five world-space vertices, represented by one effective rigid body. Each `Body` has a world center, mass, positive world-diagonal inertia and free linear and angular velocities about the center. The drive supplies new states each frame. Tissue history (`memory` and `peakStrain`) and clutch payout persist throughout the maneuver. Interactions within a frame affect both tools and the tissue. Frame `k` starts at `k·dt` with `k` starting at zero. Row `k` contains this step’s reactions and gathered marker velocities at its end. The next pose and free twist are prescribed independently of these reactions. All calibration samples may be used together.

Grid node `(i,j,l)` is at `h` times that index triple. The transfer stencil starts at `floor(position/h − 0.5)` per coordinate and spans three nodes per dimension. Off-grid contributions are skipped without padding or renormalization. Nodes below `1e-7` mg are zeroed. Contact excludes the support radius itself. The arc includes both angular bounds and excludes projections beyond them. Strand projections use the closest clamped segment, with the first segment winning exact ties. A closest point within squared distance strictly below `1.1920929e-7` mm² of either outermost tip is excluded. An excluded projection has zero resistance. No extrapolation or wraparound applies.

## Specimen

Return a finite twelve-entry `Params` array in the inclusive box below. The target is the specimen at replay preload. The rig repeats the same calibration `Program` at two clamp settings. The reaction capture uses vector `R` and the optical capture uses vector `O`. Both start from the prescribed initial state, including zero history, zero `peakStrain` and zero payout. The geometry, drive and exposure schedule are identical. In the combined sample matrix channels 0–11 come exclusively from `R` and the remaining channels exclusively from `O`. Changes in preload affect only the parameters, never the prescribed initial state.

Express each difference below in units of that entry’s box width. Between clamp settings each entry `O[k] − R[k]` changes by an unknown continuous amount with unknown sign: the magnitude `|O[k] − R[k]|` is drawn independently and continuously uniform in `[0.030, 0.115]` for tissue indices 0–5 and in `[0.012, 0.045]` for interface indices 6–11, with signs chosen equiprobably (flipped if needed so `R` stays in the box). After optical capture, the clamp is reseated at the same setting for replay. The magnitude of `O` minus the replay target is `0.0075` times a common specimen factor for indices 0–5 and `0.0038` times that factor for indices 6–11. The factor lies in `[0.78, 1.22]`. Reseating signs are independently equiprobable across entries and fixed for a specimen throughout its captures. All three vectors lie in the box. There is no measurement after reseating. The driver passes the returned vector directly into replay without any offset.

| Indices | Meaning | Range per entry |
|---|---|---|
| 0–3 | instantaneous shear modulus by region, kPa | 1 to 4 |
| 4–5 | relaxing fraction for regions `{0,1}` and `{2,3}` respectively | 0.10 to 0.72 |
| 6–7 | contact support radius in grid spacings by body | 1.18 to 1.98 |
| 8–9 | axial to transverse viscous drag ratio by body | 0.025 to 0.36 |
| 10–11 | axial interfacial shear yield speed by body, mm/ms | 0.012 to 0.058 |

### Material response

The intact elastic response is `μ(FFᵀ − I) + λ log(max(det F, 10⁻⁶)) I`, with `λ = 3μ`. Retention is `exp(−dt/tau)`. Each particle carries a fading tensor memory `memory` and an irreversible scalar peak distortional strain energy `peakStrain`, both initialized to zero.

At each step, let `J = max(det F, 10⁻⁶)` and `b = FFᵀ`, computed in double precision to avoid cancellation near identity. Define the dimensionless distortional Neo-Hookean strain energy measure

`W = max(0, 0.5 (tr(b) − 3) − log(J))`.

Update the irreversible ratchet `peakStrain = max(peakStrain, float(W))`. Compute the continuous softening damage factor

`D = 0.50 (1 − exp(−max(0, peakStrain − 0.0004) / 0.0018))`.

Let the damaged non-volumetric instantaneous branch be `B_d = (1 − D) μ (FFᵀ − I)`. The volumetric bulk term `3μ log(J) I` remains intact. The returned Kirchhoff stress in world axes is

`stress = B_d + 3μ log(J) I − fraction · memory`.

On return, update the particle memory to `retention · memory + (1 − retention) · B_d`. Use separate `memory` and `peakStrain` states per particle, with no rotation or projection of either history variable. The operator is called once per particle per frame, before scatter.

### Embedded nonlinear stick-slip contact

The output is a pre-sized vector with one pair of impulses per `Site` in input order, each applied **to tissue**. `Site.v` is pre-contact nodal velocity. `Site.mass` is nodal mass. For each body `j ∈ {0, 1}`, `arm[j]` points from body center to node, `tangent[j]` is the local axial unit vector for an active contact, `resistance[j]` is the dimensionless transverse coefficient including support attenuation, `drag[j]` is the axial viscous ratio, and `yieldCap[j]` is the axial interfacial shear yield speed in mm/ms. At projection distance `d` strictly below `h` times the body support parameter, `resistance` is `12(1 − (d/(h support))²)²` for a valid projection and otherwise zero. A zero resistance requires zero impulse (norm at most `1e-8`). The tools are embedded. Both directions of transverse loading count. A node can interact with both tools simultaneously.

The required impulse field obeys all of the following simultaneous conditions.

* Final velocity changes obey linear impulse balance at each node and on each tool. The tool receives the opposite impulses from all its nodes plus the attachment impulses below. Angular momentum changes by the corresponding moments about its center, with the supplied inertia. Each final tool velocity at a node includes the angular contribution there.
* For an active pair `(i, j)` with `resistance[j] > 0`, let the relative velocity (final tool velocity at the node minus final nodal velocity) be `w = U_j(arm[j]) − u_i`. Decompose `w` along `t = tangent[j]` into axial scalar `w_∥ = w · t` and transverse vector `w_⊥ = w − w_∥ t`. The required impulse per unit nodal mass is
  `p_ij / m_i = resistance[j] · w_⊥ + clip(resistance[j] · drag[j] · w_∥, −resistance[j] · yieldCap[j], +resistance[j] · yieldCap[j]) · t`,
  where `clip(x, −c, +c) = min(c, max(−c, x))`. There is no separate impact, Coulomb normal-load coupling or positional correction.
* For each active pair the Euclidean discrepancy between submitted impulse per unit mass and this physical requirement must be at most `0.0002` mm/ms. This is checked on every call, including simulations during fitting. The observer recovers both final tool twists from the impulses. The host accumulates reactions and updates the node velocities.

### Shared take-up clutch

The needle eye is the start point of the arc. Two elastic limbs connect it to vertices 0 and 4 of the driven span, in that order. They interact with the grid through the two bodies only. The directions and point arms are frozen for each step. The tracked poses set geometry, while the extensions are incremental state variables. Do not reset the extensions from the distances between tracked points.

The input `tools[0].clutch` gives each unit direction `n` from eye to endpoint and `arm[l][j]` from center of body `j` to its attachment for limb `l`. Fill its mutable `tension` array with two tensile **impulses** `Q`, initially zero. The other body's clutch field is unused. The needle receives `+Q n` at the eye and the span receives `−Q n` at the endpoint. These impulses and their moments add to the negatives of the tissue impulses and their moments. All reactions in the output use these totals.

For clarity, let `p_ij` be the tissue impulse at site `i` from tool `j` and `r_ij` its site arm. For each tool, `P_j` is the sum of attachment impulses minus `Σ_i p_ij`. `L_j` is the sum of attachment arm cross attachment impulse minus `Σ_i r_ij × p_ij`. Use the following simultaneous equations with the embedded nonlinear contact law above.

* The final nodal velocity is `u_i = Site.v + (p_i0 + p_i1) / Site.mass`. Final tool velocities are `v_j = free.v + P_j / mass` and `ω_j = free.w + L_j / inertia`, dividing componentwise. At arm `r` use `U_j(r) = v_j + ω_j × r`.
* Each limb starts a `Program` with signed extension `e = 0.012` mm. Cumulative payout `a` starts at zero. At each frame the host supplies `paid = a` and `trial[l] = b_l = e_l + 0.085 dt` in mm. The `0.085` mm/ms take-up is external.
* Let `[x]_+ = max(0, x)`. The common release for this step is `δ = [((Q_0 + Q_1)/dt − 85)/120 − a]_+`. The initial yield force is `85` mg mm/ms² and the hardening stiffness is `120` mg/ms². Payout advances to `a + δ` and cannot reverse.
* The next signed extension is `E_l = b_l + dt n_l · (U_1(arm[l][1]) − U_0(arm[l][0])) − δ`. The limb spring stiffness is `3200` mg/ms². The tensile law is `Q_l = 3200 dt [E_l]_+`. Negative extensions persist as slack. The host advances `e` to `E` after the call, using its float reaction accumulators. The release acts on both limbs, even a slack one. The laws apply even with no active grid contacts.
* Each `Q` must be finite in `[0, 10000)` with absolute tensile law residual at most `0.0002` mg mm/ms. The observer evaluates these equations and the nonlinear nodal residuals from the submitted impulses in double precision on every call. It also checks dissipation during the contact step. Let `K` sum `½ m |velocity|²` over active nodes and both tool centers plus `½ Σ I_i ω_i²` over tool rotation components. Use pre-contact nodes and free tools before, and final velocities after. The following increase, in mg mm²/ms², must be at most `0.0002`.

```
K_after − K_before
+ 1600 Σ_l ([E_l]_+² − [b_l]_+²)
+ 85 δ + 60 ((a + δ)² − a²)
```

A simulated particle must remain inside `[1.5h, 13.5h]` on each axis with `0 < det(F) < 4` at every step. In scored replays every determinant must also remain in `[0.65, 1.45]`. These are numerical limits for this phantom.

## Measurements

`identify(const Record&)` receives a calibration `Program`, `samples` and `sigma`. `Trace.rows` and `samples` are indexed by frame then scalar channel. For `M` markers there are `12 + 3M` channels in this order.

* Needle reaction impulse XYZ and moment of impulse XYZ about the needle center.
* Thread reaction impulse XYZ and moment of impulse XYZ about its center.
* Post-transfer particle velocities XYZ, in `Program.markers` order. Marker indices are zero-based `Seed` indices.

### Sensor frame misalignment, three-state bandwidth and exposure

During calibration acquisition (never in replay), each tool's six-axis reaction sensor has an unknown static wrist mounting misalignment consisting of a scalar bridge gain `g_j`, a 3-D rotation `Q_j = exp([θ_j]_×) ∈ SO(3)` and a 3-D sensor origin offset `c_j` in mm:

`P_j^sens[t] = g_j Q_j P_j[t]`, `L_j^sens[t] = g_j Q_j (L_j[t] − c_j × P_j[t])`.

Separately, the optical tracking camera has an unknown static 3-D orientation misalignment `Q_opt = exp([θ_opt]_×) ∈ SO(3)` applied to every marker's 3-D velocity before exposure, registration and wrapping:

`v_m^cam[t] = Q_opt v_m[t]`.

The two reaction sensors share a three-state switching bandwidth controller. At physical frame `t`, a hidden state `bank[t] ∈ {0, 1, 2}` selects retention `ρ = 0.08` for state 0, `0.34` for state 1, or `0.64` for state 2. The initial state is uniform over `{0, 1, 2}`. Each subsequent run switches uniformly to one of the two other states. Each run length is uniform over integers 3 through 7 that fit the remaining frames and leave either zero or at least three frames. The controller changes coefficients without clearing the filter.

For each scalar channel with sensor-frame physical output `y` (`P_j^sens`, `L_j^sens` for channels 0–11, and `v_m^cam` for marker channels), start `z[−1] = 0`. For the twelve reaction channels `z[t] = (1 − ρ) y[t] + ρ z[t−1]`. Marker channels are unfiltered (`z[t] = y[t]`). At each `t` a shared independent uniform fractional lag `f = phase[t]` in `[0.02, 0.48]` gives clean exposure `(1 − f) z[t] + f z[t−1]`. The filter runs at every physical frame, including during readout gaps. Exposure mixing, gain faults, drift and noise never feed back into `z`. Both schedules are stored by the rig for replay and omitted from the calibration log. The driver and `simulate` always return raw physical world-frame rows.

`sigma` gives nominal independent noise standard deviations by scalar channel in the channel's units. A missing vector has all components NaN. Each six-component tool stream has a fixed integer clock delay `d_j ∈ {−2, −1, 0, 1, 2}` drawn independently subject to covering every exposure (`d_0 · d_1 ≤ 0`, not constrained to sum to zero). Sample `k` refers to exposure `t = k − d_j`. Out-of-range samples are missing. Each scalar tool channel also has an unknown additive affine drift in sample time. Optical marker samples use exposure `t = k` and share an unknown additive 3-D registration velocity at each frame (in camera axes). Nominal errors are Gaussian. Gross errors include intermittent complementary-phase gain compression and pickup on a whole tool reading, preferentially under load, and individual marker vectors contaminated by slower background motion and large tracking errors. Missing intervals and gross errors are distinct. No corruption flags beyond missingness are supplied.

### Calibration acquisition envelope

Each calibration has 24 distinct markers, six per region, and `T = 48`, `52` or `56` frames. Each calibration duration occurs four times. In the twelve records the four instrument settings `r = 0, 1, 2, 3` each occur three times. With scale `s = 0.8 + 0.12r`, the standard deviations below apply to each component. These are absolute scales, independent of signal power.

| Channel | Sigma | Range |
|---|---:|---:|
| Linear impulse | `0.00027s` | 0.000216–0.0003132 mg mm/ms |
| Moment of impulse | `0.00096s` | 0.000768–0.0011136 mg mm²/ms |
| Marker velocity | `0.000095s` | 0.000076–0.0001102 mm/ms |

For each tool `j ∈ {0, 1}`, bridge gain `g_j` is uniform in `[0.82, 1.22]` with `|g_j − 1| ≥ 0.05`, Rodrigues vector `θ_j` has components uniform in `[−0.26, 0.26]` rad with `‖θ_j‖ ≥ 0.12` rad, and lever-arm offset `c_j` has components uniform in `[−1.8, 1.8]` mm. Optical camera Rodrigues vector `θ_opt` has components uniform in `[−0.11, 0.11]` rad with `‖θ_opt‖ ≥ 0.05` rad.

In addition to clock-edge loss each tool has one contiguous gap of 3–7 samples starting at an admissible integer in `[0, T − length]` (gaps may reach sample `0` or `T − 1`). Gap lengths are uniform integers and starts are uniform over positions that keep every exposure `t ∈ [0, T − 1]` present on at least one tool and leave enough dual-present exposures for the corruption budget. All six channels of a tool are absent together. For every exposure at least one tool reading is present and free from gain compression and pickup. Either tool can still have nominal noise and drift. Each tool independently draws an integer fault count `m_j` uniform in `[7 + r, 11 + r]`. Select needle corruption first, then thread, considering only exposures with both readings present and no prior corruption. Load is the Euclidean norm of the clean delayed sensor-frame six-vector divided componentwise by its sigmas before taking the norm. Corrupted samples are those with the largest loads after multiplication by independent uniform factors in `[0.5, 1.5]`, later sample first on ties. Each corrupted reading comes from the complementary sampling phase: in the two-row mixture for that reading alone, replace `f` by `0.5 − f`, apply a single gain uniform in `[0.97, 0.996]` to that alternative six-vector, and add independent Gaussian pickup with a shared standard deviation uniform in `[8, 16]` sigma units. Ranking uses the original phase. Nominal noise and drift still apply. Replay always uses the original phase. Drift in sigma units has independent uniform intercept in `[−7, 7]` and slope in `[−6, 6]` at normalized sample time `2k/(T − 1) − 1`.

Each frame loses 15–19 markers, cycling through these counts in increasing order with wraparound from a record-specific starting count. Independently, 5, 6 or 7 of all 24 markers are affected by background lock per frame for `T` of 48, 52 or 56 respectively. Both subsets are sampled uniformly without replacement within each subset. Only their visible members are measured. Each affected marker has one gain uniform in `[0.2, 0.65]` on its clean rotated velocity and independent Gaussian tracking errors with a shared scale uniform in `[6, 21]` sigmas. Registration in sigma units starts at zero before frame zero. Each frame retains 65% of the previous offset and adds independent Gaussian innovations per coordinate with standard deviation 4, 7 or 10 respectively for these durations. All additive errors, including independent unit-normal noise in sigma units, follow the gains. Gaussian additions are zero mean before drift and registration. There is no padding or interpolation of missing data. Each vector gain and pickup scale is drawn separately. Missing values take precedence over contamination.

The optical instrument measures wrapped velocity phase along each camera axis. Its unambiguous velocity interval is `[−0.004, 0.004)` mm/ms. After camera rotation, exposure, background gain, registration, tracking error and nominal noise, each visible scalar `v` is recorded as `v − P floor(v/P + 0.5)` with `P = 0.008` mm/ms. A positive half-period maps to the negative endpoint. This operation precedes conversion to float. `sigma` is the scale before wrapping. Reaction readings, raw simulation and all scored replay channels are unwrapped and world-aligned. Missing markers stay missing.

Scored programs have 512 particles, 24 markers, 36–80 frames, `h` in `[1, 1.6]`, `dt` in `[0.04, 0.08]`, `tau` in `[0.2, 1.5]`, masses of tools in `[5, 60]` and inertia components in `[5, 1000]`. Free speed is below 1.05 mm/ms and angular speed below 0.3 rad/ms. All four tissue regions are populated. Data are synthetic and fixed. Fitting has no access to the second maneuver. Its geometry and drive can differ even on the same specimen.

## Local driver format

Whitespace-separated decimal numbers. A `Program` starts with particle count, marker count, frame count, `h`, `dt`, `tau`. Each particle has XYZ, mass, volume, region. The marker indices follow. For each frame there are two `Body` records (center XYZ, mass, inertia XYZ, free linear XYZ, free angular XYZ), then radius, start angle, end angle, and five XYZ vertices.

* `./bench fit` reads a `Program` followed by `sigma` and the sample matrix in row order. The driver maps `-999` to NaN in samples. Output is twelve parameters followed by `T` phase values and then `T` bank states.
* `./bench` reads a `Program` followed by twelve parameters. Output is minimum and maximum determinant including initialization, all `Trace.rows`, all `Trace.clutch` rows (`Q_0`, `Q_1`, cumulative payout after the frame), then for each particle its final XYZ and nine entries of `F` in row order. Floats are printed with ten significant digits. Extension code should never print.

## Scoring

Twelve hidden specimens each have a calibration and an independent clean replay. The grader checks the entire replay output at the box midpoint against the clean trace at that same midpoint (including determinant extrema, all channels, both tensile impulses and cumulative payout at every frame, final positions and final `F`), with componentwise absolute tolerance `0.0003` plus `0.00002` times absolute target. It also runs the replay with the returned parameters and scores against the clean trace at the target replay parameters.

Define RMS as the square root of the arithmetic mean of squared scalar entries. For parameter errors divide each signed estimate error by that parameter's box width before taking RMS. Relative errors are `RMS(prediction − truth) / RMS(truth)`, using all entries together. All reference denominators are positive. For deformation the compared fields are final `F` minus identity, including every entry and particle. Reactions and marker velocities include every replay frame, both bodies or all markers, and all three world-frame coordinates. For each of the two reaction scores concatenate the raw and clean exposure values of the corresponding world-frame replay loads before computing a single relative error. Each raw scalar and each exposure scalar appears once. For replay frame `k`, use both returned schedules at `k mod T` for the prediction, and the true schedules at the same index for the target. `T` is calibration length. Apply the three-state filter (`ρ ∈ {0.08, 0.34, 0.64}`) and exposure equations in replay frame units even if `dt` changes. Initialize `z` once at replay start. Only schedule indices wrap. No sensor frame misalignment, integer delays, gaps, gain faults, drift or additive errors apply in replay. Marker velocities, deformation and all midpoint comparisons use raw world-frame outputs without filtering or exposure mixing.

The panel contains two specimens per replay duration. For each column the pooled gate uses the arithmetic mean of the twelve specimen errors. Each duration gate uses the larger of its two specimen errors. Every bound is inclusive. The first two errors are parameter RMS for tissue (indices 0–5) and interface (indices 6–11). The remaining four are relative errors for linear impulse, moment of impulse, marker velocity and deformation, respectively.

| Gate by replay frames | Tissue | Interface | Linear | Moment | Marker | Deformation |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.00940 | 0.00481 | 0.00140 | 0.00142 | 0.00437 | 0.00642 |
| 36 | 0.00791 | 0.00415 | 0.00117 | 0.00103 | 0.00288 | 0.00424 |
| 44 | 0.00825 | 0.00493 | 0.00134 | 0.00136 | 0.00363 | 0.00679 |
| 53 | 0.00937 | 0.00472 | 0.00126 | 0.00148 | 0.00417 | 0.00545 |
| 62 | 0.01010 | 0.00548 | 0.00224 | 0.00204 | 0.00489 | 0.00742 |
| 71 | 0.01070 | 0.00546 | 0.00217 | 0.00174 | 0.00489 | 0.00772 |
| 80 | 0.01120 | 0.00577 | 0.00128 | 0.00144 | 0.00743 | 0.00960 |

Reward is 1 only if the build, physical checks, twelve midpoint checks, all individual comparisons against their duration limits and all pooled checks pass. Otherwise reward is 0.
