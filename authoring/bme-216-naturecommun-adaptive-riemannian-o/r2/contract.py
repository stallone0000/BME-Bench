from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]
t=root/'tasks'/here.parent.name
s=(root/'easy-pool'/(here.parent.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('## Two coordinate systems','## Tissue, matrix and detector coordinates')
s=s.replace('All inputs are read-only.', '''* `confidence(self, field, tracks, spacing)` returns a **[2,N]** table of probabilities that the reported centers are genuine links, in the original row order. If omitted, every probability is 0.5.

All inputs are read-only.''').replace('map.\n\n* `confidence','map.\n* `confidence')
s=s.replace('The host calls these methods','The host calls the extension methods')
s=s.replace('Do not inspect caller state','Do not register hooks, inspect caller state')
s=s[:s.index('For each channel c')] + '''### Scanner geometry

Each color c has a depth-dependent lateral affine distortion. The calibration table b has shape **[2,D,3,2]**. The third axis selects a translation, an x coefficient and a y coefficient, in that order. The last axis gives (x,y) components in native voxels. For any undistorted native moving point q, clamp its z to [0,D−1] for lookup only and interpolate the table linearly between adjacent depths. Denote the resulting vectors by b₀, b₁, b₂ for that channel. The raw detector point is

    X = 2 q_x/(W−1) − 1
    Y = 2 q_y/(H−1) − 1
    Δ = b₀ + X b₁ + Y b₂
    R(c,q,b) = q + (Δ_x, Δ_y, 0).

Keep x,y unbounded for point transfer. True translation components have magnitude ≤ 3 and true slope components ≤ 1.85. Stage wander, chromatic runout and jitter coexist with smooth changes in scanner gain and skew. Stage jumps and gain resets may occur at different depths, independently by channel. The fixed scan defines the reference. Neither tissue map includes detector distortion.

### Tracer stream

The full array has shape **[2,N,6]** with N = 16D per color in scored pairs. The two channels have separate lists. Rows give (p_x,p_y,p_z,r_x,r_y,r_z) in native voxel coordinates. The fixed bead location p can be fractional. A bead carried by the gel can move relative to the tissue. Write h(p) for its unknown displacement within the reference tissue frame and t for the true forward tissue displacement. A genuine link reports r near

    R(c, p + h(p) + t(p + h(p)), b).

Evaluate t by trilinear interpolation of native displacements. The shared matrix motion h is smooth and clamped on all six faces. It can have broad translation and shear in the interior, tapering to zero at the boundary. Relative motion can reach order one voxel, with smaller axial excursions in voxel units. The images describe tissue, not the bead-bearing matrix. Only tissue motion belongs in the returned fields. No separate estimate of h is requested.

Genuine links include ordinary localization noise, roughly 0.03–0.25 voxel standard deviation per component depending on channel, depth and brightness. Gaps in lateral coverage can span a depth band. A minority of links overall are contaminated. Contamination includes large mismatches, coherent false associations and unresolved neighbors that displace a centroid by only a fraction of a voxel. A local band may have mostly contaminated links. The target label is one for a genuine link and zero for any of these contaminations, regardless of residual size. Reported centers can fall outside the field of view. The service supplies no labels, images, regimes or reference maps.

''' +s[s.index('## Acquisition sequence'):]
s=s.replace('| Window side |\n|---:|---:|---:|\n|4|14|3|\n|2|16|5|\n|1|22|5|','| Window side | Available rows per color |\n|---:|---:|---:|---:|\n|4|14|3|8D|\n|2|16|5|12D|\n|1|22|5|16D|')
s=s.replace('Its result must always have **native** shape [2,D,2] and units.', '''Each call receives the indicated prefix of each list. Old rows retain their values and positions. Its result uses the full native table shape [2,D,3,2] and native units even on the coarse grid. A [2,D,2] translation table is also valid and specifies zero slopes.''')
s=s.replace('the host calls `inverse` once.', '''the host calls `inverse` once. On scored pairs it then calls `confidence` once with the final forward field, the full tracks and native pitches. The service uses a separate instance of the fixed loss for measurements, with the same schedule, calling the scale and iteration hooks on both instances.''')
s=s.replace('Every returned offset component must have absolute value ≤ 4.', '''Each returned translation component must have magnitude ≤ 4 and each slope component magnitude ≤ 2.5. These slope bounds keep each lateral linear part orientation preserving over the allowed sizes. Each probability must lie in [0,1].''')
s=s.replace('Both final maps must','Using float64 on submitted values, both final maps must')
s=s.replace('For A through D','For A, B and D only').replace('With a the last returned table', 'With a the last returned calibration table')
s=s[:s.index('* C is')] + '''* C is the Brier score, the mean of (returned probability − target label)² over all 2N links.
''' +s[s.index('* D is'):]
s=s.replace('* E is the two-way round-trip RMS in µm.', '* E measures two-way round-trip error relative to local bending. First compute the cycle RMS in µm.').replace('Return the square root','Take the square root')
s=s[:s.index('* F measures')].rstrip()+''' Divide the cycle RMS by max(1e−8 µm, K). To compute K, for each axis i take the mean of ‖S(t[p+eᵢ]−2t[p]+t[p−eᵢ])‖₂² over every native center with both neighbors along that axis, where eᵢ is one index step. K is the square root of the **sum** of the three means. This normalization accounts for variation in interpolation difficulty across samples.
* F measures calibration over the full detector footprint. For each returned table a_s, channel c and integer native depth z take the RMS of ‖S(R(c,q,a_s)−R(c,q,b))‖₂ in µm over all W×H integer centers q at that depth. Average these 6D RMS values with equal weights across all three levels, both channels and all slices.

## Acceptance

There are five acquisition regimes with 24 scored pairs each. Expansion emphasizes local swelling pockets. Chromatic combines differential color drift and uneven staining. Axial combines large axial pitch, axial motion and stage slips. Blur combines optical mismatch with lower bead precision. Combined includes all these stresses. Matrix motion, spatially uneven bead coverage, detector gain changes and false-link clusters can occur throughout.

For each metric take the arithmetic mean of the individual pair scores within each regime. Pooled is the equally weighted average of all five regime means. Every entry below is an inclusive upper bound on the corresponding unrounded value. Each pair must also pass every hard check.

| Scope | A (µm) | B (µm) | C | D | E | F (µm) |
|---|---:|---:|---:|---:|---:|---:|
GATES

''' +s[s.index('The host also runs'):]
s=s.replace('and all offset tables within maximum absolute difference 1e−5 in voxel units','and all calibration and confidence tables within maximum absolute difference 1e−5 in their returned units')
s=s.replace('N = 0, zero true drift','zero rows per channel throughout, zero true drift')
s=s.replace('Use at most two CPU threads','Use at most two CPU compute threads')
(t/'environment/CONTRACT.md').write_text(s)
