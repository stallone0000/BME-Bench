# Multiview coronary subtree reconstruction

## Coordinate and observation model

One call represents a static, gated 3D coronary phantom. All views refer to the same anatomy. There is no time axis or history. Positions are column vectors in a common right-handed Cartesian frame in mm. The origin is the isocenter. Radii are in mm. Each 2D detector has its own signed (u,v) axes in mm relative to the projected isocenter, with no pixel rounding, perspective or axis reversal. For view v, ideal projection is P[v] times the 3D position. Observed positions additionally contain an unknown common translation for that view. Log radii are natural logs relative to 1 mm with an unknown common additive gain per view. These offsets and gains are constant within a case only.

Every node has a fixed ID from 0 through N-1. ID 0 is the known root. Other IDs have no spatial or traversal order. The supplied outdegrees are exact, but the edges and the link from slots to IDs are unknown. For each active node q (positive outdegree), the slots describe its outgoing edges. The query row a for q is its zero-based rank among active IDs in increasing order. There are A such rows. No padding, masks, missing views, inactive query rows or implicit self edges occur. Hidden trees have 4 to 16 nodes. The interface also accepts a two-node smoke case.

Each segment is sampled at 17 homologous parameter values t=k/16 for k=0,...,16, proximal to distal. This parameter follows the underlying chord before bending, with no arc length reparameterization. The segment shares both position and radius with its parent and child nodes at the ends. Very short true segments (chord at most 2.5 mm) are straight with linear radius. Longer segments have smooth, possibly reversing bends, gradual taper and possible focal narrowing. A narrowing can be much narrower than the observed depression. Vessel walls are represented by circular cross sections. There is no voxel grid.

## Inputs

The fixed driver calls `inference.decode_clusters(scan, xy)` once per case. The scan dictionary contains finite NumPy arrays. Treat all inputs as read-only. Dimensions below use V=5 views, S=32 slots, K=17 samples. All arrays are real floating point except the integer degree vector.

| Key | Shape | Meaning |
|---|---|---|
| root | (4,) | Exact root x,y,z,r |
| degree | (N,) | Number of children, 0, 1 or 2 |
| hint | (N,3) | Coarse 3D location in node order, exact at root |
| proj | (V,2,3) | P, orthonormal rows, views jointly span 3D |
| start | (A,V,2) | Noisy detector coordinates of the query node |
| start_r | (A,V) | Noisy log radius at query node |
| pos | (A,V,S,24) | Lifted detector coordinates of the child endpoint |
| top | (A,V,S,3) | Noisy indicators of the child's own outdegree in order 0,1,2 |
| bend | (A,V,S,15,2) | Detector displacement from the straight chord at interior k=1,...,15 |
| logr | (A,V,S,K) | Blurred log radius samples including both ends |
| psf | (V,K,K) | Known profile response, output index first, input index second |

For a detector coordinate d let h=(d+80)/160. Each coordinate contributes six (sine,cosine) pairs at phases 2πfh for f=1,2,4,8,16,32, all u pairs before v pairs. Features also have additive noise. The driver provides xy of shape (A,V,S,2), the fixed detector estimate in mm. For each coordinate independently it selects the largest feature dot product on the 1601-point inclusive uniform grid from -80 to 80 mm (first index for ties). See pipeline.invert and core.make_position_lookup for floating-point details. All physical coordinates are inside the field of view.

For true edge samples X[k], r[k], ideal bend is P[v] applied to X[k] minus the 3D chord point (1-t)X[0]+tX[16], i.e. the difference is taken in 3D before projection. Ideal observed log profile is psf[v] @ log(r) plus view gain. The supplied matrix includes all boundary effects, including endpoint extension. No further padding, offsets or shifting of k apply. Blur acts only on log radius. Start measurements are unblurred. Child topology scores need not sum to one.

Slots are independently shuffled across queries and views. In each view every real child has at least three slots. Counts can be very asymmetric. Some slots report a coherent spurious trajectory, including erroneous radii or topology. Genuine predictions have both slot noise and shared view-dependent errors. A compromised projection of a vessel may have jointly shifted tips, distorted bends and biased lumen estimates across all its slots. There are no known reliability labels. Typical uncertainty scales are sub-mm for individual coordinate measurements, around a mm for coarse hints, up to several mm for shared offsets, and order 0.1 in log radius. These describe scales, not hard noise bounds.

## Required implementation

Edit the two indicated Python modules in /workspace. The verifier uses fresh copies of top-level *.py files in one process for the suite. No other workspace files are loaded. Keep core.py and pipeline.py byte-identical. Imports must work with python3 and the supplied packages. Do not modify the runner, inputs, or interpreter state to bypass evaluation, inspect other processes or grading files, or use persistent information across cases. CPU only, two cores, at most 3 GiB total working memory. The whole verification has a 600 s timeout.

1. Return `parents, weights` from `inference.decode_clusters(scan, xy)`. Parents has shape (N,) with integer-valued IDs, parents[0]=-1. Each other node has exactly one parent, all parent counts equal degree, and every node must be reachable from the root without a cycle. Weights has shape (N-1,V,S). Edge row e always denotes the incoming edge to child i=e+1. Weights[e,v,s] is the support in [0,1] given to slot s of view v of its predicted parent's query. For each query, view and slot the sum across siblings must be ≤1+1e-8. Each row and view must have mass (sum over slots) either zero or at least 2. Each edge needs nonzero mass in at least three views.
2. The driver calls `vessel.restore(scan, parents, pooled)`. Here scan excludes pos, top, bend and logr. Pooled contains mass of shape (N-1,V), and xy, top, bend, logr with the query/view/slot axes replaced by edge/view. Each value is the support-weighted arithmetic mean within that parent and view, zero at zero mass. No averaging across views or conversion out of log space is applied. Return `nodes, interior` of shapes (N,4) and (N-1,15,4) in absolute world x,y,z,r. Interior index 0 represents k=1. The driver supplies both ends from nodes, expanding the tree breadth first with children in increasing ID order. The full edge and node arrays must use finite real numbers. Root errors in all four components must be strictly below 1e-6. Every coordinate must be within [-80,80] and every radius within [0.075,4] including endpoints. All interface and structural constraints apply to every case.

## Acceptance

There are 12 hidden acquisition and morphology regimes of 60 trees each. For geometry, compare outgoing curves separately for each parent ID. At a bifurcation select the permutation minimizing the sum of squared Euclidean distances of the two distal xyz endpoints to truth. An exact tie pairs increasing predicted child IDs to increasing true child IDs. This matching applies to all five geometry measures. Topology uses original IDs without matching.

For each case compute arithmetic means as follows, giving every edge equal weight, including short edges. Distances in xyz use the Euclidean norm. Samples at shared endpoints count on each incident edge.

| Error | Per-tree definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Centerline (mm) | Mean xyz distance over edges and all 17 k | 0.164 | 0.182 |
| Distal (mm) | Mean xyz distance at k=16 | 0.194 | 0.220 |
| Direction (degrees) | Mean angle over edges and k=1,...,15 | 2.26 | 2.58 |
| Radius (mm) | Mean absolute radius error over edges and all 17 k | 0.0219 | 0.0265 |
| Minimum lumen (mm) | Mean over edges of absolute difference between each curve's minimum sampled radius and its reference minimum | 0.0256 | 0.0363 |
| Attachment | Fraction of nonroot IDs with incorrect parent | 0.005 | 0.014 |

For the angle, take the vector X[k+1]-X[k-1] independently on each curve, divide each by max(norm,1e-9), clamp their dot product to [-1,1], then take arccos in degrees. Regime values average the case values equally. Pooled values average the 12 regime values equally. Binary reward is 1 only if all constraints and all ceilings hold, including equality at the ceilings, using unrounded values. Otherwise reward is 0. The public smoke checks only interface compatibility.
