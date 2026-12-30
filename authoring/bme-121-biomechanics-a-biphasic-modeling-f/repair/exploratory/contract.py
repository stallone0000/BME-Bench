from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace("Return a one-dimensional sequence of eight finite numbers.","Return a one-dimensional sequence of eight finite numbers for the production mesh. The effective parameters may differ from the latent physical parameters. Only predictions are evaluated.").replace('No alternate entry points, state files or executables are read.', 'The verifier calls no other submission entry points. You may define and call your own helpers within these files, including library symbols in the compiled solver.').replace('Keep the supplied element','The two-frame smoke case is exempt from the grading acquisition protocol and requires only finite output of the specified shape. Keep the supplied element')
s=s.replace('The discrete response','The same parameter domains apply to the latent and production vessels. The discrete response').replace('In sorted order the 15 true loads are within 0.35 kPa of an evenly spaced ramp from 1.35 to 18.45 kPa after dividing by a common unknown factor in [0.96,1.015].','Sort the true loads in ascending order and divide each by a single unknown factor in [0.96,1.015]. Each result lies within 0.35 kPa of the corresponding point on a 15-point linear ramp from 1.35 through 18.45 kPa inclusive.').replace('At most one of the last three channels can be missing from any row.', 'Only channels 2–4 can be missing, at most one cell per row and at most five cells in total.').replace('five nominal RMS instrument error scales','five nominal instrument error scales').replace('The initial phase is unknown.', 'The initial phase is unknown.')
i=s.index('All six instruments')
j=s.index('Four rows additionally')
s=s[:i]+'''

All six instruments, including the gauge, have additive sinusoidal interference from a shared clock whose speed drifts. In units of the corresponding scale (p_std for the gauge), the interference in channel k at row j is

`A sin(phase[k] + direction × 2π j / T + B (j − 7)²)`.

Angles are radians. Unknowns shared across all channels and frames are amplitude A in [1.38,1.45], direction ±1, central period T in [5,11] frames and curvature B in [−0.025,0.025] radians per frame squared. Each phase is arbitrary and constant modulo 2π. Independent zero-mean Gaussian perturbations with standard deviation 0.00004 scales represent residual numerical readout jitter in this synthetic calibration. The coherent interference dominates. Gauge clipping applies to the sum of interference and jitter only, before adding the true pressure.

'''+s[j:]
s=s.replace('## Specimen dictionary','## Specimen dictionary\n\nCalibration uses the latent material on the n-element mesh. The given a0, b0 and n also define the production mesh.').replace('For each, a separate sweep has eight increasing exact pressures in [0.8,22] kPa. The second is the comparison load 2 kPa.', 'For each, the separate validation sweep uses exact pressures [0.8, 2, 4.7, 8.1, 12.5, 16.3, 19.6, 22] kPa in that order. The second is the comparison load.').replace('Every state must be finite and satisfy all checks.', 'The following checks apply at every validation load on each mesh. All entries must be finite.')
s=s[:s.index('Compare matching')] + '''### Mesh transfer and errors

For the same reference radii and validation loads, the verifier computes two independent sweeps with the latent parameters. The target uses 2n elements. The uncorrected response uses n elements. Both regenerate the pre-stretch at their own nodes. Your production response uses n elements and the single returned vector. No sensor effects enter validation.

Use fractional current wall depth from 0 at the lumen to 1 at the bath on each mesh. Compare interior pressure node i on the production mesh to node 2i on the target mesh for i = 1,…,n−1. For porosity and stresses, compare cell averages. Cell i (zero based) uses the arithmetic mean over both quadrature points in element i of the n mesh and the arithmetic mean over all four points in elements 2i and 2i+1 of the 2n mesh. Average before taking absolute differences. No other interpolation or boundary samples enter these fields.

For geometry the three quantities b−a, b+a and b²−a² are each divided by their own value at 2 kPa, separately in each sweep. For each axis let D(X) be the arithmetic mean of the indicated entry errors comparing response X with the target. Relative means |X/target − 1| and absolute means |X − target|. Each listed entry has equal weight.

The dimensionless specimen score on each axis is **D(production) / max(D(uncorrected), 10⁻¹²)** with the floor in that axis’s units. Thus a score of 1 normally means the same error as using the exact latent parameters on the production mesh. Each axis has its own denominator for each specimen. No rounding precedes comparison.

| Axis | Entries and error | Mean ceiling | Individual ceiling |
|---|---|---:|---:|
| Geometry | Relative, last six loads, three apparent ratios | 0.450 | 0.627 |
| Flux | Relative Q, all loads | 0.389 | 0.592 |
| Porosity | Absolute fluid fraction, all loads and cells | 0.392 | 0.598 |
| Pressure | Absolute pore pressure in kPa, all loads and interior nodes | 1.01 | 1.24 |
| Radial | Absolute radial stress in kPa, all loads and cells | 1.26 | 1.28 |
| Hoop | Absolute circumferential stress in kPa, all loads and cells | 1.23 | 1.51 |

The mean is the unweighted arithmetic average of the twelve specimen scores, computed after normalization. Every mean and every individual ceiling is inclusive. All checks must pass for reward 1.0. A missing result or any failure gives 0.0. There is no ranking or tie-break.
'''
p.write_text(s.replace('interpretation. ','interpretation. ').replace('frames. \n','frames.\n').replace('0.010. \n','0.010.\n'))
p=Path('instruction.md')
s=p.read_text().replace('periodic interference','interference from a drifting clock').replace('Recover a single material and pre-stretch description per segment.', 'Return a single effective material and pre-stretch description per segment for the production mesh. The target uses twice as many elements through the wall. The production model must improve on the uncorrected mesh error in geometry, flow and porosity while preserving internal pressure and stress accuracy.')
p.write_text(s)
