# Registered slice forecast

## Scope and entry points

Use deterministic CPU computation. The verifier runs offline with two CPU cores, a 600 s total timeout and a 3 GiB working-memory budget. It imports Python modules from /workspace. Complete both missing methods in place. Extra local modules are allowed. Leave the mesh, constitutive laws and public interfaces intact. Use only the supplied scan arrays and public code. No access to grading files, other processes or hidden data, and no cross-cohort state or input mutation.

* `mech_hyper.MechCoupledTumorVarf.__call__(self,u_old,state,log_D,log_G,dt)` returns the new nodal fraction, shape (B,64). The old fraction has this same shape. The state comes from the existing solve_mechanics at the left endpoint. Both log fields have shape (B,98). The time increment is a positive scalar in days.
* `td_mechHyp.MisfitTD(scans).calibrate()` returns a finite NumPy float64 array of shape (B,33), one row per subject in original order. Columns 0 through 15 are parameter scores for the small-strain branch, 16 through 31 for finite strain. Every score must lie in [-2.35,2.35]. Column 32 is the weight for finite strain, inclusive range [0,1]. Hard selection is allowed. Both branches must be runnable even at zero weight.
* The existing `td_mechHyp.predict(initial,times,fields,finite)` must return float64 (B,len(times)-1,64,3), all scans after the initial condition, in time order. Channels are fraction and the two displacement components in x,y order. Each full branch prediction is checked against independent replay at your scores. Absolute error must be at most 1e-7 at every entry. Standalone programs are never invoked.

## Data and clock

Each call receives one dictionary of NumPy float64 arrays. B is the batch size, up to 112 subjects. A regime shares a schedule and acquisition conditions. Rows describe distinct slices. Use each row's entire observed history. There is no online update within a scan and no future measurement. The one-scan forecast uses the final time supplied.

| Key | Shape | Meaning |
|---|---|---|
| times | (6,) | Strictly increasing scan days relative to the initial scan at 0. Adjacent gaps are 1 to 3 days. |
| initial | (B,64) | Exact reference fraction at time index 0. |
| mean | (B,5,98) | Subject-specific prior center on triangles. |
| modes | (B,5,98,16) | Spatial loading maps in the same units as mean. |
| data | (B,4,64,3) | Measurements at time indices 1 through 4. Missing scalars are NaN. |
| sigma | (B,4,1,3) | Positive nominal standard deviations broadcast over nodes. |
| design | (B,4,64,3,22) | Scanner and registration response maps. |
| period | (B,4,64,2) | Positive phase periods in mm for x and y displacement. |

Let fields equal mean plus the contraction of the last axis of modes with the subject's 16 scores. In channel order these fields are log E, initial log D, initial log G, daily change of log D, daily change of log G. Logs are natural, relative to one kPa, one mm²/day and one inverse day respectively. At elapsed day t the relevant logs include t times their daily change. Stiffness is time independent. Scores are approximately independent standard normal draws clipped to the allowed interval. Each subject has a single underlying mechanical branch for the entire history. Both branches occur with equal prior frequency. Tissue heterogeneity, proximity to the boundary, growth rates, drift, acquisition quality and scan gaps vary.

The clean signals are unblurred nodal fractions and absolute in-plane displacements in mm, relative to the material reference, with no subtraction of initial equilibrium displacement. At each measured scalar the scanner contribution is the dot product of its design row with a common 22-vector of independent standard normal amplitudes for that subject. Measurement noise has an independent zero-mean Gaussian component with standard deviation sigma. Intermittent artifacts can add several nominal standard deviations of locally coherent bias. They affect fraction, displacement or both, in 2 by 2 node patches aligned with the grid origin, independently across scans. Offsets can differ between displacement components and vary slightly within a patch. Individual channels can drop out. The fraction channel is unbounded after noise. Each measured displacement including all errors is reported modulo its own period L in [-L/2,L/2), with the positive endpoint represented by the negative one. Missing scalars convey no numeric value. No phantom seed or artifact label is supplied.

## Physical and numerical conventions

Node j has material coordinates (2 times (j mod 8), 2 times floor(j/8)) in mm. The origin is node 0. Both array indices increase in the positive physical directions with x fastest. No flips, periodic extension, ghost nodes, padding or image resampling. All 64 nodes are in the domain. Each square is split between its lower right and upper left nodes. The exact triangle order, constant basis gradients X,Y and nodal integration weights lump are in mech_hyper.py. Triangle areas are all 2 mm². Nodal fraction is continuous and piecewise affine. Coefficients and stresses are constant on each triangle. Displacement is clamped on all outer edges. There is no flux across the outer boundary.

The included mechanical solver defines both branches, including the reduced displacement space, load sign, fixed nonlinear iteration count and stress convention. Use its returned state at each scan, including a new equilibrium at the forecast time. The tuple holds displacement (B,64,2), first Piola components (xx,xy,yx,yy,zz) in kPa, J, mean compressive stress p in kPa and the four in-plane deformation gradient entries (a,b,c,d) in row-major order. The gradient component convention is derivative of coordinate i with respect to reference coordinate j. Out-of-plane stretch is one. J and p are (B,98), and scalar identity entries in the small-strain branch broadcast across that shape. Transport uses identity geometry in that branch even though the physical displacement is nonzero.

The following weak balance specifies the required transport output. One interval is one step of length dt in days, with no interpolation or substeps. All tissue coefficients, stress, geometry and the reaction source use the left scan and its elapsed day. For every continuous piecewise affine nodal test function v, the pre-clipping fraction q at the right scan satisfies

    integral_lumped J v [ (q - old)/dt - G old (1 - old) ]
      + integral J D exp(-H p) (F^(-T) grad v) dot (F^(-T) grad q) = 0.

Both integrals cover the reference mesh. The first uses equal vertex quadrature within each triangle, with old evaluated separately at each vertex. The second is exact on each triangle. D and G are positive physical values from the supplied logs. H is exp(self.log_H_fixed) in inverse kPa. Clip q pointwise to [0,1] after the balance, before storing or advancing. Every observed and forecast state is propagated from the given initial condition. The replay never resets the field to a noisy scan.

## Acceptance

The verifier checks both branches independently for every subject, at all six scans. Their nodal fractions must stay in [0,1], and the determinant of I plus the actual piecewise affine displacement gradient must stay in [0.60,1.45] in each triangle, including for the small-strain branch. The clamped boundary and zero-flux rule apply throughout. The grader uses the fixed replay engine for physical checks and scoring. Predictions that fail the trajectory check, nonfinite values, invalid shapes, invalid scores, process failures or timeouts receive zero.

Only the withheld final scan is scored. For each evaluated quantity take the componentwise weighted mean of the two complete branch results using weights (1-w,w) from column 32. This mixing is after forward propagation. For material fields mix the log values at the final day including the daily change. For each subject and each row below compute sqrt(mean((mixed - truth)^2)) over exactly the indicated entries with equal weights. The truth is the clean latent field of the subject's actual branch. Average subject errors arithmetically within each regime. The pooled result is the arithmetic mean of the 12 regime means. All inequalities are inclusive with no rounding.

| Error | Entries per subject | Pooled maximum | Maximum in any regime |
|---|---|---:|---:|
| Fraction | 64 nodes | 0.01325 | 0.0171 |
| Displacement (mm) | 64 nodes × 2 components | 0.00214 | 0.00300 |
| First Piola stress (kPa) | 98 triangles × 5 listed components | 0.00260 | 0.00319 |
| Log stiffness | 98 triangles | 0.0144 | 0.0193 |
| Log diffusivity and proliferation | 98 triangles × 2 fields | 0.181 | 0.228 |

Additionally every subject must have forecast Dice at least 0.70. Each mask contains exactly the nodes with fraction strictly greater than 0.25. Threshold the mixed forecast and the clean truth separately. Dice is twice the intersection count divided by the sum of mask counts, or one if both are empty. There is no connected-component filtering. Reward is 1.0 only if all checks pass, otherwise 0.0.
