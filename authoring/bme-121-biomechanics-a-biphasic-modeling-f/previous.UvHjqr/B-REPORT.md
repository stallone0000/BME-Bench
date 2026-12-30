# Blind arterial inflation verification

**Disposition — needs_a_repair.** The submitted oracle produced valid equilibrium states on all 96 loads. It missed six specimen checks and five mean ceilings. Every regime had a failure. No thresholds or fixtures were changed after freezing.

## Public audit and independence

All 28 public hashes matched the handoff. No identifying publication, repository, machine or mirror details were found. The approved ARM64 physics-robotics image starts as root. The manifest disables networking and requests CPU only. The moving mesh, profile interpolation, anisotropic skeleton, permeability and coupled residual are genuine upstream components. The public contract provides the scoring conventions used here. The old tests were moved unopened into the private preblind directory. The six replacement files were hashed in b-controls/blind.sha256 before opening the solution.

## Workloads and certification

Seeds 121370 through 121381 generate twelve equally weighted specimens. Each regime contributes one specimen per coupling mode and one sixth of each mean. IDs 0–1 lose registration at the four lowest loads, 2–3 at the four highest. IDs 4–5 and 6–7 test periods of 5 and 11 frames. IDs 8–9 use a 0.083 mm wall on a 0.395 mm lumen radius and 10–11 a 0.157 mm wall on a 0.253 mm radius. Meshes span 16 to 24 elements. Clock directions alternate, drift reaches ±0.0098, and three to five cells are missing. All fixtures retain flow readings. Removing every flow reading would make permeability unidentifiable because scaling permeability and signed flux together leaves the remaining channels unchanged.

A private damped Newton solve uses the hashed kernels to synthesize calibration states and held-out truth. Only the two submissions and checked public sources enter a fresh candidate build. Fitting and the bridge sweep run separately as an unprivileged user. Each exact sweep spans 0.8 to 22 kPa with the second load at 2. The trusted library reconstructs each state, reassembles the residual, and checks endpoints, orientation, volume, fluid fraction, signed flux, elemental drops, integrated midpoint pressure and solid area. Stress evaluation repeats the cached profile interpolation at both quadrature points. Geometry uses the three separately normalized ratios. One failed invariant or individual ceiling fails the specimen. Each axis also has a mandatory mean check. Missing specimens invalidate means.

The harness imposes a 565 second deadline and 2600 MiB per candidate process. It samples container RSS at roughly 40 ms intervals against 3 GiB. Sampling can miss short peaks or double count shared pages. Manual controls also use a 3 GiB Docker limit. The native run uses Harbor's shared main container and the manifest's 4096 MiB allocation.

## Harbor 0.28.0 and controls

| Run | Pass | Fail | Failed specimen IDs | Failed means | Reward | Verifier seconds | Sampled MiB |
|---|---:|---:|---|---|---:|---:|---:|
| oracle | 7 | 11 | 1, 2, 5, 6, 8, 10 | geometry, flux, porosity, radial, hoop | 0.0 | 47.551253 | 431.07 |
| nop | 0 | 18 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | geometry, flux, porosity, pressure, radial, hoop | 0.0 | 18.926704 | 314.49 |
| standalone | 0 | 18 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | geometry, flux, porosity, pressure, radial, hoop | 0.0 | — | 310.84 |
| static | 0 | 18 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | geometry, flux, porosity, pressure, radial, hoop | 0.0 | — | 425.13 |
| malformed | 0 | 18 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | geometry, flux, porosity, pressure, radial, hoop | 0.0 | — | 425.44 |
| prior | 0 | 18 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | geometry, flux, porosity, pressure, radial, hoop | 0.0 | — | 557.97 |
| matched | 0 | 18 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | geometry, flux, porosity, pressure, radial, hoop | 0.0 | — | 428.21 |
| competent | 18 | 0 | — | — | 1.0 | — | 557.21 |

Both native trials had zero exceptions. The 600 second harness gives 12.62× the measured oracle verification time. The untouched starter fails the bridge. Standalone uses linear compliance and Darcy flow without assembly. Static uses a converging forward solve with constant material. Malformed returns eight NaNs. Prior replays the archived independent QR Newton solver and bounded joint fit with componentwise soft L1 refinement. Matched uses that estimator with the supplied forward solver. Competent builds on the independent fit by removing the four highest residual frames, refitting the remaining load coordinates, scanning 101 frequencies by harmonic regression and jointly refining frequency, amplitude, six phases, material, drift and true loads.

## Accuracy and headroom

Margin is 100 × (1 − oracle error / ceiling). A negative number indicates a violation. Maximum refers to the largest specimen error. All errors below are from complete sweeps.

| Axis | Statistic | Oracle | Competent | Prior | Matched | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|---:|
| geometry | mean | 0.0014226867549124436 | 4.6515699388143656e-05 | 0.0042966216667630315 | 0.004296619495267643 | 0.000769 | -85.005% |
| geometry | maximum | 0.006179462041531895 | 0.0002890936763302074 | 0.012896110701069448 | 0.012896110627716376 | 0.00183 | -237.676% |
| flux | mean | 0.007886421410159453 | 0.00023171948457721922 | 0.02109681643005407 | 0.021096804650487484 | 0.005 | -57.728% |
| flux | maximum | 0.02278807605518371 | 0.001139337541053137 | 0.03933040468975725 | 0.03933040557102972 | 0.00926 | -146.092% |
| porosity | mean | 0.002076044677531421 | 7.038675907428971e-05 | 0.007071158597526435 | 0.007071153462592812 | 0.0015 | -38.403% |
| porosity | maximum | 0.006313782151327045 | 0.0003694415360305414 | 0.014195268228690229 | 0.014195261409552564 | 0.00471 | -34.051% |
| pressure | mean | 0.0009844314421398037 | 3.4514340230266895e-05 | 0.004090598666273649 | 0.004090598979469396 | 0.00105 | 6.245% |
| pressure | maximum | 0.0023595576032187262 | 0.00023206589775058667 | 0.014492681488101532 | 0.014492679370686217 | 0.00216 | -9.239% |
| radial | mean | 0.004638611831248695 | 0.0001379556022556243 | 0.01432475456038441 | 0.014324742105946227 | 0.00287 | -61.624% |
| radial | maximum | 0.016660052559837102 | 0.0006209064011130334 | 0.047220381471203166 | 0.047220196857616706 | 0.00501 | -232.536% |
| hoop | mean | 0.047640780915937576 | 0.0017999722294039847 | 0.16914719892160004 | 0.16914697260734354 | 0.0305 | -56.199% |
| hoop | maximum | 0.23176735997702438 | 0.01014703659710697 | 0.7050218708796768 | 0.7050192853630404 | 0.0712 | -225.516% |

## Reproducible counterexample

Use specimen 1, seed 121371, descending acquisition, four low-load disturbances, reciprocal radial pre-stretch and a 7.2 frame clock. The following are the individual errors.

| Axis | Oracle | Competent | Ceiling |
|---|---:|---:|---:|
| geometry | 0.006179462041531895 | 9.062295981103012e-05 | 0.00183 |
| flux | 0.02278807605518371 | 0.0006951827073849309 | 0.00926 |
| porosity | 0.0030353139403755673 | 0.0003694415360305414 | 0.00471 |
| pressure | 0.0016659096746537319 | 4.0285908260878675e-05 | 0.00216 |
| radial | 0.005557175901754623 | 0.00023326896801047263 | 0.00501 |
| hoop | 0.021729536574705163 | 0.0011149997466353438 | 0.0712 |

12 of twelve oracle statistics have less than 15% headroom. The oracle trims frames but models the remaining coherent pickup as independent uncertainty. Fit the common clock explicitly and verify recovery on fresh phase, frequency and acquisition draws. Include low and high band loss and wall extremes when calibrating the ceilings. Test against the clock-aware control before release. If a standard harmonic fit clears the limits, revise the measurement challenge and document it publicly. Avoid choosing seeds to rescue the oracle.

From the repository root, replay with the following commands. The native script replaces the two named Harbor job directories. The summary script reads the resulting trial files and private control outputs.

```bash
id=bme-121-biomechanics-a-biphasic-modeling-f
c=authoring/$id/b-controls
sha256sum -c "$c/blind.sha256"
bash "$c/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for k in standalone static malformed prior matched competent; do bash "$c/run.sh" "$k"; done
docker rmi -f bmebench-b-$id:verify || true
python3 "$c/summary_blind.py"
```

**Additional release blocker.** The competent control passed all 18 checks with reward 1.0. The current task fails the required discrimination gate.
