# Round 0 engineering report

## Scope and integration

This is an offline reconstruction problem at the output of the slot prediction heads. See PROVENANCE.md for the exact paper and commit crosswalk. The upstream weights and separate segment network were unavailable. No checkpoint, training run or patient data is required or simulated as a claimed reproduction. The core geometry is a recursively reconstructed tree of 3D generalized cylinders with endpoint residuals and shared junctions. Each query has 32 unordered hypotheses per view. The five projections, point spread matrices, corrupted hypotheses and coarse node identities are new phantom measurements designed to exercise this decoder.

The shared NumPy path in core.py retains the upstream octave features, lookup and tree accumulator. pipeline.py uses fixed 2D lifted coordinate inversion, calls inference.decode_clusters, checks disjoint support, pools measurements, and sends only summaries and metadata into vessel.restore. The upstream DecodedTree frontier expands the returned parents through count_edges, get_node and select_incomplete_node_idx. make_parents_single and make_branches_single derive incidence and validate paths. These outputs determine the measured geometry and attachment error. The single-view routines remain as reference code. The oracle extends the decoder in place and replaces the segment module. The verifier pins both shared files. A separate solver with working numerical code cannot supply a result while the decoder remains untouched.

The reference uses capacity-constrained association with cycle repair, robust iterative reassignment using semantic, projected and profile agreement, common offset estimation and multiview reweighting. The geometric fit combines a smooth displacement basis and a separate short-segment rule. Lumen estimation profiles out smooth background variation under the known blur and searches localized depressions with joint gain correction. No case indices, labels or generator parameters enter through the interface. The task is research-only and has no clinical validation.

## Measurement and reproducibility

The dedicated ARM64 CPU image was built using the exact requested tag and base, with no installations. Harbor 0.28.0 parsed task.toml. No GPU or compose overlay is needed. Each manual invocation used run with networking off, two CPUs, all four thread limits set to two, and a 3 GiB memory and swap limit. The final-check script launches a clean container per trial, applies the requested implementation and runs tests/test.sh. Worker and grader exchange numeric arrays. Truth remains on the grader side. The time is the verifier's measured evaluation interval including phantom generation and worker execution. The peak below is the container cgroup memory.peak, with no GPU allocation.

Each suite contains 12 × 60 cases. Development seed 345. Preliminary stress checks used 90843291 and 19522843. Both passed but some worst-family margins were below target. We adjusted the worst-family limits before running a new independent seed 93318648, retaining all calibration logs under evidence. The oracle and pooled limits stayed fixed across these checks. The new seed changes the anatomy, measurements and corruptions within each family, not the family definitions. Reproduce it with a-controls/unseen.sh. The final directory contains raw per-family values. Both pairs agree exactly on all 72 family metrics, including attachment. This tests the numerical implementation and controls. A blind frontier model trial has not been conducted.

| Trial | Reward | Evaluation s | Peak MiB | Timeout / time |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 23.487 | 87.80 | 25.5× |
| dev2 | 1.0 | 29.306 | 88.38 | 20.5× |
| unseen1 | 1.0 | 34.502 | 88.61 | 17.4× |
| unseen2 | 1.0 | 22.150 | 88.44 | 27.1× |

## Dual acceptance limits

Headroom is 100 × (limit − error) / limit. The worst row uses the largest family mean separately on each axis. Attachment is a discrete identity check summarized as an error fraction and excluded from continuous calibration. All structural, interface, coordinate, radius, root and support checks passed every tree in all four reference runs with zero violations allowed.

| Lock | Error | Ceiling | Dev | Room | Independent | Room |
|---|---|---:|---:|---:|---:|---:|
| pooled | Centerline mm | 0.164 | 0.13556687 | 17.34% | 0.13603050 | 17.05% |
| pooled | Tip mm | 0.194 | 0.16006984 | 17.49% | 0.15965292 | 17.70% |
| pooled | Direction degrees | 2.26 | 1.84298560 | 18.45% | 1.82224776 | 19.37% |
| pooled | Radius mm | 0.0219 | 0.01783309 | 18.57% | 0.01767220 | 19.31% |
| pooled | Minimum mm | 0.0256 | 0.02128504 | 16.86% | 0.02061629 | 19.47% |
| pooled | Attachment fraction | 0.005 | 0.00019841 | 96.03% | 0.00000000 | 100.00% |
| worst | Centerline mm | 0.182 | 0.14443478 | 20.64% | 0.14403514 | 20.86% |
| worst | Tip mm | 0.22 | 0.17000269 | 22.73% | 0.17250236 | 21.59% |
| worst | Direction degrees | 2.58 | 2.04025604 | 20.92% | 2.11666596 | 17.96% |
| worst | Radius mm | 0.0265 | 0.02019053 | 23.81% | 0.02077596 | 21.60% |
| worst | Minimum mm | 0.0363 | 0.02855135 | 21.35% | 0.02774771 | 23.56% |
| worst | Attachment fraction | 0.014 | 0.00238095 | 82.99% | 0.00000000 | 100.00% |

## Mechanical controls

| Control | Reward | Pooled center | Tip | Angle | Radius | Minimum | Attachment | Families over at least two caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — | Interface failure |
| standalone_bypass | 0.0 | — | — | — | — | — | — | Interface failure |
| decoupled_or_static | 0.0 | 0.55622876 | 0.67261383 | 9.32079036 | 0.04384911 | 0.09616773 | 0.00019841 | 12 |
| strong_competent_baseline | 0.0 | 0.13779702 | 0.16006984 | 2.22217145 | 0.02372332 | 0.03380564 | 0.00019841 | 6 |

The untouched decoder raises NotImplementedError. The separate solver uses its own lookup and complete reconstruction and returns the correct curve array shape on smoke. The actual verifier still enters the unchanged module and fails. The static control uses topology-aware capacity matching, single-pass grouping, geometric least squares and calibrated log-radius averaging. The strong control shares the reference assignment, cycle handling, camera corrections and robust endpoint solver. It uses a curvature-penalized displacement fit with iteratively reweighted projection residuals and an adaptive second-difference inverse for the blurred log profiles with junction constraints. It matches the oracle tip error. Both pooled radius measures fail, with the same two failures in families 3, 4, 6, 8, 9, 11. The table below uses zero-based IDs.

| ID | Main interacting stresses | Radius | Minimum | Failed family axes |
|---:|---|---:|---:|---|
| 0 | Moderate taper and mixed caliber | 0.01724425 | 0.01705573 | None |
| 1 | Tortuous branches and tip scatter | 0.02047525 | 0.02039749 | None |
| 2 | Foreshortened bifurcations | 0.01994971 | 0.02109707 | None |
| 3 | Severe profile blur and focal narrowing | 0.02892628 | 0.05339738 | Radius mm, Minimum mm |
| 4 | Short segments, ghosts and narrowing | 0.02696249 | 0.04086521 | Radius mm, Minimum mm |
| 5 | Registration drift and high bend scatter | 0.01698856 | 0.01735682 | None |
| 6 | Log noise and wide profile blur | 0.02981768 | 0.05029430 | Radius mm, Minimum mm |
| 7 | Crowded adjacent short bifurcations | 0.01784571 | 0.01882352 | None |
| 8 | Minority branches and coherent distractors | 0.02851008 | 0.04532997 | Radius mm, Minimum mm |
| 9 | Tortuosity with blurred focal loss | 0.02872220 | 0.05144460 | Radius mm, Minimum mm |
| 10 | Projected sibling overlap and false tips | 0.02008841 | 0.02375759 | None |
| 11 | Mixed high motion, profile blur and short branches | 0.02914918 | 0.04584797 | Radius mm, Minimum mm |

## Runtime trace and handoff

On development case 0 of family 0 the instrumented final image reconstructed ten edges with ten incidence entries. The profile in final/trace.log shows 7 frontier selections, 32 recursive node lookups, 77 edge count calls and one invocation apiece of the cluster extension, segment recovery, parent construction and branch extraction. The one-edge smoke fixture also ran on both the starter and solved workspaces. PUBLIC-HANDOFF.md freezes all nine public files. The original MIT notice accompanies the private package as UPSTREAM-LICENSE and must travel with any source redistribution.
