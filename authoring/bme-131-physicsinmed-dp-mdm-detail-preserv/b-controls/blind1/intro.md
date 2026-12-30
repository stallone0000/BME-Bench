# Role B independent verification · Round 1

**Needs Role A repair.** The native oracle fails all five limits on train 03 and consequently all five pooled limits. It passes the other 23 trains, replay and integrity. The strong independent solver meets every limit on this counterexample. Across the full suite it fails unseen-spectrum error on nine trains distributed evenly across periodic, late and burst acquisition.

## Reproducible phase ambiguity

Run `bash "$b/diagnose.sh"` after the manual build below. The private script calls `make(3)` with seed 392914 and reconstructs the same scan under five initial phase choices. The unmodified branch duplicates the native errors. The 38 × 34 grid has eight coils and four shots including the reference. The smooth sinusoidal field has amplitude 145 Hz. The maximum absolute drift components are 1.42504742 radians, 1.76644929 rows and 1.64162291 columns. The maximum signal amplitude is 0.93. There are 987, 991, 987 and 992 acquired bins and 162 corrupt entries among 29,064 peripheral coil entries. The maximum coil power normalization error is 2.39 × 10⁻⁷ or less.

| Train 03 | Detail | Unseen | Decay | Calibration | Inlier |
|---|---:|---:|---:|---:|---:|
| Oracle | 5.8476588355 | 4.8688987898 | 1.1232599506 | 1.6799656447 | 1.4868803324 |
| Strong | 0.0077509456 | 0.0095420434 | 0.0030140425 | 0.0031616250 | 0.0077850948 |
| Diagnostic +2π | 0.0059912518 | 0.0056340270 | 0.0030604642 | 0.0019764196 | 0.0080561775 |
| Ceiling | 0.01945 | 0.01565 | 0.00748 | 0.00609 | 0.01535 |

The oracle initializes the two endpoint phase maps independently in `Chemical.initial`. Endpoint complex data cannot distinguish integer turns. Interpolating the phase to the two middle echoes makes those choices observable. Shifting only the last endpoint by +2π immediately after initialization removes the failure on this scan. The other tested shifts fail. Role A should resolve the relative turn using middle-echo agreement under the water/fat model and the field bounds, then rerun the full suite. A constant shift is only a diagnostic for this counterexample. No reference change was made. Full precision is recorded in `b-controls/blind1/diagnosis.txt`.

