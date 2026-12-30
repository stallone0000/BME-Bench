# Two-source array reconstruction

## Scope

Work in `/workspace`. The runner imports the existing `reconstruct.reconstruct(sensors, mask, noise, field)` once and calls it separately for each recording. Supply the two missing parts of the inverse system.

* In `fmcg/fitting/inverse_solver.py`, preserve all bytes before the indented `def solve(` line. Implement `InverseSolver.solve(self, field)` there. Return `(r, state)`. You may include helpers after that line. The state is an arbitrary in-memory object local to this call and may be None.
* In `fmcg/fitting/_inverse_utils.py`, implement `recover(solver, field, r, lead, state)`. Return `m`. You may use the rest of this file for helpers and imports.
* The driver passes the same solver instance, field, positions and state to the second stage. It computes `lead = solver.lead(r)` between calls. Keep inputs, positions passed to recover, the driver, the shipped operator, solver setup and other library files unchanged. Use this physical model. Only these two Python modules are editable, each at most 1 MiB as a regular file. Extra workspace files are ignored. The verifier checks fixed source bytes and runs the package in an isolated Python 3 process from a clean directory. The smoke script is outside that package.

No external program entry point is graded. Use the installed CPU libraries, at most two threads and no network, downloads or persistent state between cases. Results must depend only on the current inputs. Seed any random operations. Do not inspect verifier files, patch the runtime or use side channels. Do not use standard input or output for data exchange. Execution must finish within the 600 s verifier budget for the whole suite, including setup. Target under 3 GiB total peak memory. There is no speed score.

## Coordinates, samples and units

Inputs are NumPy arrays in float64 except for the boolean mask. There are two sources in fixed order, fetal then maternal. Axes are always signed Cartesian x, y, z in a right-handed frame. The nominal array center is the origin. Sensors lie in the xz plane, +y points into the body and +z is cranial. The 16 sites form a nominal 4 by 4 grid with 40 mm pitch. Use actual coordinates and row order.

| Array | Shape | Meaning |
|---|---|---|
| sensors | (16,3) | Site positions in mm |
| mask | (16,3) | True for each measured site and axis. Let C be the number of true elements. |
| noise | (2000,C) | Separate empty-device measurement in pT on the same channels and clock rate. There is no temporal alignment with field. |
| field | (K,250,C) | Noisy total magnetic field in pT |
| r | (K,2,3) | Estimated positions in mm, constant within a block |
| lead | (K,C,6) | Field in pT per nA m² for the submitted positions. Columns are fetal xyz then maternal xyz. |
| m | (K,250,2,3) | Estimated magnetic moments in nA m² at every sample |

Channel order is the true entries of mask in C order, site first with axis varying fastest. Typically two axes per site, with some additional unavailable channels. No missing values occur within observed arrays. All unmeasured axes, including whole-site losses, are withheld. The supplied solver exposes `self.noise`, `self.axis_mask` (boolean CPU tensor), `self.forward_model.r_sensors` (CPU tensor in metres), `self.whitening_matrix` and `self.lead`. The latter accepts float64 NumPy positions in the same format as r, with any positive block count. It returns the unwhitened masked operator. The underlying ForwardModel uses metres and A m² and returns µT. The solver interface handles these conversions.

All scored recordings have K = 12. Each is continuous at 250 Hz. Block k holds indices 250k through 250k+249 inclusive. Sample j of block k occurs at (250k+j)/250 seconds with time zero at the first sample. Positions switch exactly at the start of a new block. Both moments contribute at that sample with no lag. Reconstruction is offline and may use the entire record. No wrap, crop, blanking, padding, interpolation, filter delay, alignment or gain correction is applied by the grader. All samples count, including partial beats at the ends. Internal boundary treatments are up to you.

The phantoms contain independently oriented, three-dimensional P, Q, R, S and T deflections with smooth Gaussian profiles. Amplitudes, widths, beat intervals, vector orientation and within-cycle timing vary. Successive beats may overlap. The two rhythms can approach or cross each other in rate. Locations vary with respiration and other motion. The measured signal is the sum of both magnetic dipole fields and interference. Backgrounds include spatially correlated, temporally colored magnetic fields and channel-specific noise. Transients may affect individual channels without flags. The empty-device record samples the background, without cardiac sources or transient faults. No clinical recordings or diagnostic decisions are involved.

## Validity

Both outputs must be finite float64 NumPy arrays of the exact shapes shown. Each estimated location must lie within its closed box at every block. Euclidean moment magnitudes must stay within the listed limits at every sample. These are phantom limits.

| Source | x (mm) | y (mm) | z (mm) | Maximum moment (nA m²) |
|---|---|---|---|---|
| Fetal | −60 to 60 | 53 to 115 | −50 to 50 | 50 |
| Maternal | −70 to 70 | 75 to 170 | 145 to 256 | 4000 |

## Scoring

All norms below are Euclidean over all entries of the indicated array. A hat denotes your estimate. Subscripts f and m denote fetal and maternal respectively. B is the noise-free fetal field restricted to every false entry of mask in C order. The verifier computes B-hat with the full array operator at your fetal positions using only your fetal moments. No sign, scale, rotation, source permutation or time shift is fitted.

Flatten the block and sample dimensions chronologically to length T = 250K. D takes the T − 1 consecutive forward differences including transitions between blocks, with no padding. For the maternal event set E, the simulator labels the time of each maternal R pulse center, rounds to the nearest sample index (half to even), and discards indices outside [0,T−1]. Take the union of all indices within four samples inclusive of each retained index, clipped to [0,T−1]. Overlaps count once. The event metric compares fetal error during these windows to the full-record fetal RMS. Event labels are used only by the grader. All reference denominators are positive.

Compute the following errors per recording. Relative errors are ratios, with no factor of 100.

| Error | Formula | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Location (mm) | ‖r̂ − r‖ / √(2K) | 0.879 | 1.12 |
| Fetal vector | ‖m̂_f − m_f‖ / ‖m_f‖ | 0.0546 | 0.0635 |
| Maternal vector | ‖m̂_m − m_m‖ / ‖m_m‖ | 0.0263 | 0.0375 |
| Missing field | ‖B̂ − B‖ / ‖B‖ | 0.0470 | 0.0550 |
| Maternal events | √(T / count(E)) × ‖(B̂ − B)[E]‖ / ‖B‖ | 0.0468 | 0.0549 |
| Fetal increments | ‖D(m̂_f − m_f)‖ / ‖D(m_f)‖ | 0.0756 | 0.0836 |

Each of 12 regimes contains 40 independent recordings. Each regime score is the arithmetic mean of its 40 errors on that axis. The pooled score is the arithmetic mean of the 12 regime scores. Compare unrounded float64 values, with equality passing. Reward is 1.0 only if all validity checks pass on every recording and all six pooled ceilings and all 72 regime ceilings hold. Any failure, invalid output, exception or incomplete run scores 0.0.

The single `python3 smoke.py` fixture uses short arrays of random numbers. It checks imports and the output interface only. Its sizes and values do not describe a scored recording.
