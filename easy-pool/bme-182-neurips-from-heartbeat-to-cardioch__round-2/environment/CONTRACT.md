# Online ventricular reconstruction

The rig observes one complete gated cycle at a time. The target is the clean electrical and mechanical state in the heart's rest coordinates. Electrode and probe motion are acquisition artifacts. This is an engineering phantom with calibrated lead territories, without exact limb-lead identities.

## Submission and clock

* Implement `measure(trace, calibration)` in `acquisition.py` and `Encoder.recover(self, location, uncertainty, study)` in `ecg_mesh_model.py`. Preserve everything before `    def recover(` in the latter file except trailing whitespace, keep that declaration at that indentation and leave `phantom.py` byte-identical. These three modules must be regular files. Reserve the paths torch, numpy, scipy, phantom, torch.py, numpy.py and scipy.py in /workspace for the instrument and libraries. Leave those paths absent. Encoder must remain a torch.nn.Module and its condition outputs must match the calibration within 1e-6 maximum absolute difference on a float32 probe of shape (2,12,600) with the specified signs. Local Python helpers are allowed. Do not replace, shadow or modify the calibrated instrument.
* The two stages run in separate persistent Python processes with `/workspace` on the module path. The same Encoder instance receives successive calls. Only the two returned arrays cross from stage one to stage two. Inputs are read-only NumPy arrays. Scalars are zero-dimensional. Inputs are float64 except for the two int64 index arrays. Return real floating NumPy arrays of the exact shapes below, finite after conversion to float64. Indices start at zero.
* B is the number of independent rigs running concurrently. Each row contains one current beat. Row identity is stable within a run. Scalar `tick` is the beat number, incremented by one per call. At zero all rows start anew and all history must reset. Both stages must commit before the next tick is generated. No future input, revisions, learning across runs or access to hidden seeds or verifier files is allowed. Treat every run as a new rig bank. The verifier submits the same calibration values to both stages. No reading /tests or /logs or modifying /workspace during grading, including at import. The verifier compares workspace snapshots and checks worker output, process events and child CPU use.
* There are six graded runs, one per acquisition regime, each with 40 rigs and 20 ticks. Two additional three-tick runs with B equal to 2 and 6 test interfaces, outages and all physical limits. These runs are excluded from accuracy averages. They may force a simultaneous reset of all three transition factors, a fixed fixture shock (up to 2.1 mm per axis), an entire missing lead bank, additional dropouts, or bursts and gaps across the trigger. Both runs are repeated in reverse run order. Maximum absolute difference in returned heart coefficients over either replay must be at most 1e-10.
* Work deterministically, offline, on two CPU cores. No subprocesses, persistent writes, side channels or standard output from submitted modules. BLAS and OpenMP default to one thread during evaluation. The verifier allows 570 seconds from entry to its main routine through scoring, including worker startup, both replays and workspace checks. The sum of Linux VmHWM for both workers and the scoring process at that point must be at most 2160 MiB, counting shared pages in each process. The outer verifier timeout is 600 seconds. Use `python3 smoke.py` for a shape check.

## Clean state and fixture

Return `x` of shape (B,5,5) from recover. The second axis lists depolarization shift, repolarization shift, log QRS gain, log T gain and contractile reserve. The last axis follows `phantom.basis`. Coefficients are dimensionless. For one rig, `phantom.H @ x.T` multiplied columnwise by [4, 10, 0.18, 0.25, 1] gives the five physical fields at twelve channels. Shifts are in samples, positive for later events. Gains use natural logs. Reserve acts on the surface directly.

The following equations apply separately in each row at each tick. The `study` dict contains the calibration entries below, `cov` (5,5), `rhythm`, `drift`, `retention` each (B,), `response` (B,20,3) and the mechanical metadata. Legacy `rho` (B-1,) is the zero correlation between adjacent rigs. The scalar entries of the incoming temporal factors are r = rhythm, d = drift, a = retention, all zero at tick zero. They are supplied for the current transition and can change abruptly. All prior states start at zero. For graded ticks after the first, r lies in [0.90,0.96] or resets to zero, d in [0.84,0.95] or resets to zero, and a in [0.45,0.88].

* Each spatial column of x equals r times its preceding value plus an independent Gaussian innovation with covariance (1-r²) cov. This includes the marginal draw at tick zero.
* The unobserved three-axis fixture displacement u in mm equals d times its previous value plus a Gaussian innovation with covariance (1-d²) I₃ in mm². A reset of the fixture can occur independently of a rhythm break.

## Rotating collar

The probe and lead array share a rotating collar. Its hidden integer index m starts at 0 **before** tick zero. The flag `unlocked` (B,) in study equals 1 at tick zero and independently with probability 0.22 to 0.45 per subsequent graded tick and rig. The short checks can reach 0.65. At each unlock draw a new absolute index uniformly from −3 through +3 inclusive, independently of all other draws. A repeated index is possible. While locked (flag 0) retain the last index, including across rhythm and fixture resets.

Let θ = mπ/12. R is the active right-handed rotation through θ about +z, with top left block Q = [[cos θ, −sin θ], [sin θ, cos θ]]. The previous R is identity before tick zero. An eccentric cable strains the carrier at reseating. In fixed coordinates its deformation in mm obeys

```
c = a * c_previous + (1-a) * u + 1.85 * (R - R_previous) @ [1,0,0] + ε
```

Here ε is Gaussian with covariance 0.035² I₃ in mm². The heart, fixture and carrier innovations are zero-mean and independent across ticks, rigs and processes. The current u enters even at tick zero. The index change acts outside the relaxation factor.

The optical head measures lateral travel only on unlocks. Fixed study arrays `marker` (24,2), `ray` (24,2) and `pitch` (24,) give planar target coordinates in mm (radii 8 to 15), fixed unit directions and full fringe periods in mm (0.67 to 1.08). Study array `fringe` (B,24) is all NaN in a locked row. At each unlock the reading at target j is in mm, with independent errors

```
L = dot(ray[j], u[:2] + (Q - I₂) @ marker[j]) + N(0, 0.048²)
fringe[j] = (L + pitch[j]/2) % pitch[j] - pitch[j]/2
```

With probability 0.085 independently replace a reading by a uniform value on the same half-open interval [−pitch[j]/2, pitch[j]/2). All remainder operations in this contract use a nonnegative remainder.

Only the heart fields rotate relative to the numbered contacts. The calibrated `response` is fixed in the collar coordinates, in inverse mm. Before contact faults the four electrical quantities at the twelve numbered contacts are given per rig by

```
artifact = (response @ (R.T @ c)).reshape(4,5)     # row-major
f = (phantom.basis(phantom.ANGLE + θ) @ x[:4].T
     + phantom.H @ artifact.T) * phantom.SCALE[:4]
```

Only clean x in the original heart coordinates drives tissue motion and clean scoring. All lead signs, channel gains, cable paths and outages follow the numbered contacts.

## Voltage monitor

Input `trace` (B,12,600) in mV follows I, II, III, aVR, aVL, aVF, V1 through V6. Sample n is 2n ms from the nominal R trigger in a 1200 ms cycle. Each beat is an independently acquired window. QRS time is signed on [-300,299] samples around the trigger. The P component is fixed at 512 and the T centre is given by `tp` in samples. There is no realignment to the measured maximum. `calibration` is a dict of float64 arrays with `mv` (12,) positive channel factors in mV, and scalars `tick`, `tp`, `sigma` (mV), `ar` (lag-one noise correlation). All scalars in the interfaces are zero-dimensional arrays. Fixed channel signs, templates, superposition and clock conventions are defined by `phantom.voltage`.

Two other calibration entries are fixed (12,) arrays `echo` in [0.48,0.84] and integer-valued float64 `tap` in [9,23] samples. After the contact fault below, let V be the resulting `phantom.voltage` waveform. At each channel l the acquisition buffer combines two paths before baseline, electronics noise, bursts and masking. Its noiseless output at sample n is

```
(V[l,n] + echo[l]*V[l,(n-tap[l]) % 600]) / (1+echo[l])
```

Clean renderings always use a single direct path. The following acquisition statistics apply independently to each beat and lead unless specified. Gaussian perturbations have zero mean unless stated. Standard deviations are given in the corresponding physical units.

* A contact fault perturbs **all four** electrical quantities before voltage synthesis. Conditional on a fault, the four additive perturbations are independent Gaussian with means [0, 0, -0.20, -0.20] and standard deviations [5, 10, 0.29, 0.32]. The fault probability is regime-dependent, between 0.18 and 0.28. No contact indicator is supplied.
* Additive baseline variation has independent Gaussian coefficients on 1, h, cos(πh), sin(πh), with standard deviations [0.13, 0.07, 0.055, 0.055] mV and h = 2n/599 - 1. Electronics noise is stationary Gaussian with covariance `sigma**2 * ar**abs(i-j)` within this window, without wraparound.
* Independently, a burst with probability 0.05 to 0.10 adds independent Gaussian samples of common standard deviation 0.28 to 0.55 mV for 14 to 37 samples. With probability 0.065 a gap removes 16 to 43 samples. Lengths and starting samples are uniform over the specified integers and the whole cycle respectively. Intervals wrap modulo 600 and may straddle the trigger. Whole lead-beats can drop out with probability 0.025. Up to two channels including II can be absent for an entire run in a given rig. Every missing voltage is NaN. No missingness is encoded as a numeric zero.

Return `(location, uncertainty)`, two (B,12,4) arrays representing the first four electrical quantities at the contacts and their strictly positive uncertainty scales, in the order and units above. These intermediate estimates are for your reconstruction stage, with no separate accuracy target. Choose finite placeholders and positive scales for unobserved entries.

## Mechanical monitor

Additional entries in `study` are listed below.

| Key | Shape | Meaning |
|---|---|---|
| radii | (3,) | x and y semiaxes and axial length in mm |
| vertex, frame | each (B,64) | collar vertex and cardiac frame indices |
| beam | (B,64,3) | unit direction in fixed Cartesian coordinates |
| tags | (B,64) | folded signed displacement in mm |
| span | (B,64) | positive half-range in mm, constant within a track |
| noise, bias | scalar each | point and track standard deviations in mm |

The calibrated forward code is normative. `phantom.render(encoder, x, study)` returns clean voltage, lag, phase and coordinates. The timing encoder uses float32 on the unpadded 600-sample cycle with circular boundaries, lag in samples relative to II, positive for later channels. The reference is always the reconstructed clean II, even during outages. For a reported vertex v the corresponding physical vertex is `24*(v//24) + (v+m)%24`. Ideal measurements equal `phantom.tracks(x, phase, registered)`, where registered contains the study entries with vertex replaced by these physical indices. Both the moving and rest positions use the physical vertex. Frame and beam are unchanged. Beam directions already refer to the fixed frame. For reading j the unfolded value is

```
z[j] = ideal[j] + 1.25 * dot(beam[j], u) + offset[j//8] + point[j] + broad[j]
tags[j] = (z[j] + span[j]) % (2 * span[j]) - span[j]
```

Here ideal is the beam projection of the displacement from rest in mm. The fixture term is probe travel relative to the rest calibration with a mechanical lever ratio of 1.25. The phase readout wraps into [-span, span) **after** all errors. Track k comprises entries 8k through 8k+7 in the same rig and tick. The track offset and point errors are independent zero-mean Gaussian with standard deviations `bias` and `noise` respectively. Independently for each reading, broad is zero or, with probability between 0.05 and 0.10, a zero-mean Gaussian with standard deviation 3.8 mm. Track offsets are independent across tracks and ticks. All observation errors are independent of the latent innovations.

Frame f is at 24f ms, f = 0 through 49. Frame 0 is rest, frame 50 wraps to frame 0 of the **same** beat. There is no interpolation. Coordinates are right-handed x,y,z in mm with the origin at the apical tip, positive z toward the base. Vertex 24i+j is ring i (0 through 7 from apex toward base), azimuth 2πj/24 measured from +x toward +y. Only azimuth wraps. Compare corresponding vertices directly without alignment, centering or scaling.

## Binary decision

The fixed instrument renders your returned coefficients and the latent clean coefficients separately. Each of six regimes must pass. For each error take the root mean square over all entries **within one rig and tick**, then the arithmetic mean over every applicable tick and rig in that regime. Pool by unweighted mean over the six regime means. The pooled and applicable regime limits are inclusive with no rounding, trimming, assignment or tie breaking. Include all channels even during outages.

Each graded hardware profile has a distinct T centre `tp` (samples) and its own six ceilings. The last row gives separate pooled ceilings. The columns are clean voltage and its change in mV, pairwise delay in ms, position in mm, accumulated work per unit damping in mm²/s and dimensionless area error.

| Profile by tp | Voltage | Change | Delay | Position | Work | Area |
|---|---:|---:|---:|---:|---:|---:|
| 176 | 0.0093 | 0.01047 | 1.565 | 0.2067 | 78.2 | 0.007855 |
| 186 | 0.01037 | 0.01184 | 1.707 | 0.2093 | 79.9 | 0.007637 |
| 168 | 0.01091 | 0.01341 | 1.794 | 0.2006 | 70.3 | 0.007891 |
| 174 | 0.01075 | 0.01269 | 1.842 | 0.2165 | 83.4 | 0.008022 |
| 180 | 0.00946 | 0.01088 | 1.576 | 0.2261 | 91.5 | 0.008108 |
| 162 | 0.01098 | 0.01364 | 1.827 | 0.2092 | 73.4 | 0.008485 |
| Pooled | 0.00994 | 0.01174 | 1.659 | 0.2042 | 77.5 | 0.007726 |

* For voltage use predicted minus true clean voltage. For change subtract the preceding tick's voltage error array in the same rig from the current error array. Exclude tick zero only for this metric.
* For delays form `2 * (predicted_lag - true_lag)` in ms at each channel and detail index. Subtract channel j's result from channel i's result for all 66 pairs i < j. Include all three detail indices.
* For position use the Euclidean norm of the error per vertex and frame before RMS, with no division by three.
* Work is the mechanical energy dissipated per unit viscous damping. At each vertex, velocity at f is (position at f+1 minus position at f) divided by 0.024 seconds. Use the cyclic endpoint above. For truth and prediction separately form W = 0.024 times the sum over the 50 frames of the squared Euclidean speed. The retained work at that vertex is D = 0.78 times the preceding D plus current W, starting from zero before tick zero. The error is predicted D minus true D, RMS over all 192 vertices. This memory runs through every reset within the run.
* For each vertex (i,j) with i < 7, form the ordered cross product C of the two edges from that vertex to (i,j+1 modulo 24) and (i+1,j). The error is (norm of predicted C minus norm of true C) divided by the norm of true C at frame zero, using that same facet.

Every beat must also satisfy all of these hard limits. Each coefficient has absolute value at most 6. Each vertex must stay within 24 mm of its frame-zero position and travel at most 3.5 mm between consecutive frames including wrap. On each cell also form the complementary cross product from (i+1,j+1) toward (i+1,j) then (i,j+1), wrapping azimuth. Both predicted cross products must have strictly positive dot product with their respective frame-zero cross products on every frame. The relative area score uses only the first of the two triangles. The interface, pooled limits, regime limits and physical checks must all pass for reward 1.0. Any failure yields 0.0.
