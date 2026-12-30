# Role B blind pre-check

**Needs Role A repair.** The observation model leaves the in-plane translation of the scoring target ambiguous. The per-regime accuracy requirements depend on an undisclosed choice of translation.

## Observational equivalence

Let s(t) = (1 − cos(πt/7))/2 and d(t) = (0.8 s(t), 0, 0) mm. Starting from a contraction U, form two targets U ± d. In each case subtract the corresponding signed d from the first acquisition's background displacement bias and from every second-acquisition slab shift. This preserves the total displacement before encoding and the signed constraint before noise. The same basis, periods, signal losses, weights, offsets, outliers and noise can therefore give identical hook inputs. ED is unchanged. Adding deterministic offsets to independent random errors preserves independence. The contract gives neither a common registration reference nor quantitative restrictions on the time-dependent common component of either error.

For identical inputs any deterministic estimate is shared. By the triangle inequality at least one coarse RMS error is at least half the target separation. The same argument applies separately after projection onto the dense normals.

| Metric | Half separation | Individual ceiling |
|---|---:|---:|
| Coarse RMS (mm) | 0.53452248 | 0.380 |
| Dense normal RMS (mm) | 0.35417279 | 0.076 |

This conflict already occurs in a single regime. The inequalities concern the two possible truths separately for each metric. A fixed secret generator can select one truth, but the public contract gives an independent generator no way to determine the intended registration convention at this precision.

## Physical check

I used the public rest_mesh() coordinates and both face arrays in the arm64 base image, offline. For reproducibility let p = (x,y,z) in mm, r = (−y,x,0), q = t/7, and G(c) = exp(−‖p−c‖²/800). The witness contraction in mm is

    U = −s (0.13x, 0.12y, 0.09z) + s r z/550
        + 0.012 s (1−s) p sin(y/25)
        + 0.04 s³ G((−25,10,0)) p
        + 0.023 sin(2πq) G((25,−10,0)) r

I evaluated all seven frames, with normalized sums of incident face area vectors for dense normals.

| Target | Resolution | Max motion mm | Min projected ratio | Max area ratio |
|---|---|---:|---:|---:|
| U − d | coarse | 8.161654 | 0.751212 | 1.002150 |
| U − d | dense | 8.161654 | 0.751395 | 1.002418 |
| U + d | coarse | 7.706651 | 0.751212 | 1.002150 |
| U + d | dense | 7.717641 | 0.751395 | 1.002418 |

## Repair and scope

Specify an observable registration anchor or a quantitative bound and centering rule on the common shift for each frame, including which slabs and weights contribute. Document the phantom and acquisition parameter ranges needed to reproduce the intended accuracy regime. Revalidate the ceilings with those restrictions.

All 12 handoff hashes matched. No prohibited provenance was found in the public payload. The authorized arm64 image defaults to root. The fixed driver uses the mesh backend, subdivision and displacement lift. Both meshes have two oppositely directed incidences per edge. The task passed the authenticity check.

The contract stop condition applied before verifier construction. The solution remained unopened. No controls or Harbor trials were run.
