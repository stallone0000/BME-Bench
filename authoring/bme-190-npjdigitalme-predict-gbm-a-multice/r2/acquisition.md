### Follow-up acquisition

The fields f and g and both label maps are in nominal anatomical frames. Scanner effects enter the post intensities only. For channel m and nominal follow-up index i, write y = spacing times i, e = (1,0,0), s = 1−2m. The pivot c is the supplied centre. The star denotes truth.

| m | Stack | Packet k | Slice order for the readout response | ρ |
|---|---|---|---|---:|
| 0 | axial T1c | i[2] mod 4 | increasing axis 2 | 0.28 |
| 1 | coronal T2 | i[1] mod 4 | decreasing axis 1 | 0.34 |

Each stack has four unknown translations t[m,k] in mm, rotation vectors ω[m,k] in radians and relative gain changes a[m,k]. The four translations sum to zero, as do the four rotation vectors and the four gain changes, separately within each stack. The RMS of the four translation norms is in [1.4,2.1] mm, that of the rotation angles is in [2.6,4.5] degrees and |a| ≤ 0.14. R[m,k] = exp([ω[m,k]]×) is a right-handed active rotation on column vectors, with [ω]× v = ω cross v.

B is an unknown smooth scalar phase displacement in mm on the nominal follow-up grid, shared across stacks, bounded by ±4 mm and varying over centimetres. Let D₀B be its physical derivative along axis 0, using the same finite differences as for anatomical Jacobians below. On the follow-up support |D₀B| ≤ 0.56.

At each nominal voxel the ideal signal is defined by these equations in order.

    q = c + t[m,k] + R[m,k] (y − c + s B[i] e)
    p = q + g*(q)
    I[m,i] = (1 + a[m,k]) (1 + s D₀B[i]) pre[m](p)

The sample g*(q) uses trilinear interpolation with edge replication. The baseline intensity sample uses the order-three spline convention of SciPy ndimage with prefilter and nearest extension. Both sample positions are divided by spacing before interpolation. The factor 1 + s D₀B represents local signal compression or dilution within a packet. The anatomical determinant does not scale the MRI intensities. Only nominal anatomical displacements belong in the returned fields.

On nonzero follow labels the signal can be replaced. A separate smooth multiplicative receive bias in [0.78,1.22], scale in [0.94,1.06] and additive offset in [−0.008,0.008] apply per channel, in that order. Both channels can then have attenuation by a factor in [0.68,0.84] on one or two axial planes and an additive ghost on two other axial planes. Each ghost adds [0.11,0.17] times a copy shifted by ±3 or ±4 indices along axis 1 with zero padding. Call the resulting signal V.

For each in-plane position, start the readout state at zero before the first slice in the listed order. Inside the independently perturbed follow-up skull support update it to

    H_current = (1 − ρ) V[m,i] + ρ H_previous.

At each off-support voxel reset the state to zero. The state crosses packet boundaries. Independent Gaussian noise with standard deviation in [0.009,0.014] is added to the recorded state after this recurrence. Clip to [0,1], enforce a minimum of 0.001 for channel 0 inside support, and set both channels to zero outside. Thus post[0] > 0 defines the support. The label maps and skull boundaries do not supply point correspondences.

