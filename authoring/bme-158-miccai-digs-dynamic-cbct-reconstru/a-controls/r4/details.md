
### Exact counterexample and independent controls

The private `ctrl6` sources match all four files in Role B’s reproducer byte for byte. They include the archived spline operator and 96-epoch reconstruction, the mass-conserving adapter and the independent bilateral detector. The old-limit Docker reproduction is in `results/ctrl6`. It took 1178.93 seconds and scored **1.0 under those old limits**. It completed all 19 checks, so rejection under the release limits does not rely on a timeout, schema error or skipped offline fit.

The measurement run started before the new ceilings were frozen. The control does not use either new tag array. `cross.log` confirms exact equality of every original input and truth array, 32 per scan, across the full 12-scan suite. No new live ceiling excludes this control. The release image then applied the final verifier’s actual `scan_limit` function and mean limits to both sets of raw measurements in `rescore.sh`. Both scored **0.0**, with at least two errors over the limit in **12/12 scans across all six families**. The fresh control means in contract order were 0.629343, 0.060474, 1.277859%, 0.995162 mm, 0.008543 and 0.018956. All except the preview exceeded their pooled limits. See `ctrl6-scored.json`, `b-regrade.json` and `evidence.py`. The other five controls ran end to end against the final verifier.

### Orientation check and calibration history

A separate test rotated a measured scan by 90 degrees and reversed the axial coordinate, transforming the cameras, masks, gauge readings and feature coordinates. Relative errors after transforming the predictions back were 0.75% for displacement and 1.08% for the displacement gradient on 1,000 independently drawn points at 17 times. These observations test the absence of a fixed anatomical anchor. They do not prove exact equivariance of discrete optimization. See `symmetry.py` and `symmetry.log`.

The reference installer and final simulator were unchanged throughout threshold calibration. The first development cohort and separate calibration cohort provided initial limits. Earlier draws all scored 19/19 but did not satisfy the requested engineering margin band. They were retained and explicitly counted as calibration data before drawing new independent subjects.

| Archive | Seed offset | Why the limits changed |
|---|---:|---|
| initial | 1790187347 | Worst preview and determinant margins of 26.16% and 27.48% were too wide. |
| second | 445058711 | Worst half-fan tracking margin of 2.94% and determinant margin of 10.20% were too narrow. Preview reached 24.10%. |
| third | 315306653 | Sparse short-arc tracking margin was 9.93%. Worst determinant margin was 26.87%. |

The release accounts for truncated observations and coarser sampling. For short arcs the per-scan tracking allowance scales with mean normalized time between exposures, relative to 47 intervals. This is a continuous rule on the public timestamp count. The other limits use the public geometry and lag flags. No hidden case ID or subject seed selects a ceiling. The reference reads only public measurements. The final post-freeze draw was used for confirmation twice. The reported headroom applies to these tested cohorts, with no claim of identical margins for every possible future subject.
