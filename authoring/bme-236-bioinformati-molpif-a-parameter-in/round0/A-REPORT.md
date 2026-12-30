# Role A repair report

## Blind pre-check resolution

Role B found one disagreement. The contact definition in CONTRACT.md now uses exp(−0.5 (d−3.5)²), with d measured in Å. Both the protected reconstruction path and the private grader already used zero-based radial channel 10, centered at 3.5 Å. The oracle consumes the tensor passed by reconstruction. The repair preserves the upstream operators, protected digests, solution, case losses and both contact limits. There was no C report.

The private regression in check_contacts.py injects Role B’s three-pose posterior and eight fixed particles. The graded R error is 0.00016641516204646, agreeing with direct NumPy arithmetic. The former 4 Å expression gives 0.169186213791965. A second probe exercises multiple pocket centers, coincident points and the far tail. Maximum absolute tensor discrepancy across both probes was 5.05e−29. The same check compares all eight public caps to the grader. Run `bash check_repair.sh` after building the dev image. See logs/repair-audited and PUBLIC-HANDOFF.md for the audited contract digest and public manifest.


## Scope and engineering

Stage 0 passed for the masked denoising step. See PROVENANCE.md for the article, pinned code and differences from learned generation. The task is an offline conditional molecular reconstruction and compression problem. It uses one real protein–ligand complex. Generalization here concerns independent observation and geometry draws. It does not measure transfer to new receptors, disease cohorts, or drug efficacy.

The public core preserves the coordinate and Dirichlet updates from bfn_base.py, the random-mask branch and prediction interface adapted from pif4sbdd.py, the element/aromaticity map and the radial operator. In every verification, the protected observe method produces the observations, including exact clamping. The worker calls reconstruct, which evaluates the radial basis and the two required extensions. The verifier separately computes the uncertainty targets, using the upstream KL and radial kernels to grade. Digest checks pin the shared scientific code and driver. The unmodified model raises even when a functioning standalone estimator is present. Verification uses separate processes in one root container as required by Harbor. It relies on the contract prohibiting test access. There is no separate OS sandbox.

The anonymous numerical fixture retains 63 heavy atoms, 71 covalent edges and 319 local protein centers. The twelve masks and axes are in tests/fixtures.py. They cover terminal phenyl rotation, heterocycle orientation, ether and amide torsions, single-arm and disjoint regions, branched alkyl motion and partial ring masking. For each axis, the movable side is a complete connected branch. The private generator screens close approaches to the remaining molecule and pocket relative to the supplied pose, then samples five torsional poses. A 16-site pocket neighborhood, random rigid orientation, new atom and observation order, time, scale, prior and paired draws define each case. Every returned particle indexes one entire conformer. The test enforces connectivity, anchored stereogeometry, identity and inventory, without assuming the input is a clinically validated or relaxed pose.

## Reference and checks

Each of 2,016 cases has 13 or 14 free atoms. At maximum size there are 435,891,456,000 indexed pose/assignment combinations before choosing an ensemble. The joint density factors by assignment conditional on pose. The oracle retains normalization across poses after stabilizing Gaussian and Dirichlet log weights. Subset sums in C++ produce joint occupancy, with separate sums over all remaining atoms for each covalent edge. Sampling from suffix sums initializes eight particles. A count table handles nonlinear type divergence. Incremental coordinate, contact and edge residuals allow three seeded annealing runs with whole-pose changes and within-particle transpositions. All terms share a single equal-weight ensemble.

The grader recomputes posterior truth in its own process from private inputs. Its finite-sum kernel and the oracle use the same implementation. To check for shared errors, validate.py independently enumerated all 5 × 6! hypotheses using full torch distribution log densities on one reduced case per group. Maximum absolute difference was 8.45e−14. check_outputs.py verified full-size occupancy, degree and particle invariants, including order invariance, and rejected 48 corrupted submissions (logs/repair-audited).

The 2e−6 entrywise probability check, finite ranges, integer pose domain and exact bijections are hard gates. The four final oracle runs satisfied every such check in every case. They have no percentage slack. Oracle and both numerical controls passed the dense audits. Type errors are predicted-to-target Dirichlet KL. Coordinate, contact and edge errors use squared norms. The public contract specifies dispersion normalization, expected values, bounds, ties, units, time, precision and grouping. No temporal history or padding applies.

## Final Docker verification

Built the environment with the requested development tag on the authorized ARM64 base. All trials used fresh auto-removed containers, network disabled, two CPUs, four thread limits of two, 3 GiB hard memory and swap-inclusive limits, zero GPU. The installed Harbor task loader accepted the configuration. These were direct Docker runs of the real solve and test entrypoints. No frontier-agent trial or full Harbor job was run.

The original 56-case groups gave worst type losses of 0.05735722 on seed 424169, 0.05128790 on 2145145417 and 0.05951141 on 221998125. The second seed gave 25.88% headroom at 0.0692. A provisional 0.06748 limit then gave just 11.81% on the third seed. No fixed limit could keep these individual batches in the 15–24% range. All three batches therefore contribute equally to the development suite. Each of the 12 original groups now contains 168 cases. The type group cap is 0.0625. All other caps remain unchanged. Early 56-case trials in logs/dev-repair*, fresh-repair* and fresh-post* are calibration evidence only.

For the final unseen suite, verify.sh takes the first three nonoverlapping 32-bit words of the frozen contract SHA-256 in big-endian order, giving (3146363944, 68870193, 1221873694). Only the three seeds change. The grader averages all 168 errors per axis within each regime before applying the group limits, then averages the twelve means. Each suite ran twice. All 12 group vectors, pooled results and maxima matched exactly within each pair. Reproduce with `./verify.sh dev-expanded1 dev-expanded2 fresh-expanded1 fresh-expanded2`. The measured margins apply to those suites. Arbitrary other draws can vary.

| Suite | Rewards | Seconds, verifier | Peak bytes, cgroup | Timeout factor (slowest) |
|---|---|---|---|---|
| Development | 1.0, 1.0 | 60.376, 55.202 | 859697152, 857915392 | 9.9× |
| Unseen | 1.0, 1.0 | 68.161, 52.016 | 859799552, 858738688 | 8.8× |

Each cell gives the measured loss and headroom as 100 × (limit − loss) / limit. Worst means the largest group mean per axis. Every individual group was checked against its cap.

| Lock | Axis | Limit | Development | Unseen |
|---|---|---:|---:|---:|
| Pooled | Coordinate X | 0.00621 | 0.00503978 (18.84%) | 0.00499491 (19.57%) |
| Pooled | Type Y | 0.0485 | 0.03928301 (19.00%) | 0.03841746 (20.79%) |
| Pooled | Bond B | 0.0382 | 0.03102211 (18.79%) | 0.03124665 (18.20%) |
| Pooled | Contact R | 0.01515 | 0.01236884 (18.36%) | 0.01232993 (18.61%) |
| Worst | Coordinate X | 0.00875 | 0.00699757 (20.03%) | 0.00716796 (18.08%) |
| Worst | Type Y | 0.0625 | 0.04869499 (22.09%) | 0.05112478 (18.20%) |
| Worst | Bond B | 0.0458 | 0.03709533 (19.01%) | 0.03781990 (17.42%) |
| Worst | Contact R | 0.01875 | 0.01527430 (18.54%) | 0.01528836 (18.46%) |

## Mechanical controls on the full development suite

Reproduce the controls with `./verify.sh nop standalone_bypass decoupled_or_static strong_competent_baseline`. The static solver computes exact posteriors but replicates the pose with highest posterior probability and a Hungarian consensus mapping. The strong solver gets the full exact joint and edge inference, draws 1,536 posterior assignments per case, uses greedy ensemble construction and three starts with up to eight coordinate-exchange sweeps over the full candidate bank. It evaluates all four losses including nonlinear type counts. It passes the probability gates. Its restricted candidate set misses simultaneous geometric and topology targets. This evidence measures those controls only.

| Control | Reward | Pooled losses X, Y, B, R | Pooled misses | Groups missing ≥2 limits | Verifier seconds |
|---|---:|---|---|---:|---:|
| nop | 0.0 | upstream method unimplemented | — | — | 4.176 |
| standalone_bypass | 0.0 | upstream method unimplemented | — | — | 3.72 |
| decoupled_or_static | 0.0 | 0.48510677, 0.37650153, 0.81681080, 0.60861480 | XYBR | 12 | 50.49 |
| strong_competent_baseline | 0.0 | 0.00940587, 0.04141000, 0.05230658, 0.01935825 | XBR | 7 | 93.214 |

Strong baseline by regime, with failed axes against the per-group caps.

| Regime | X | Y | B | R | Misses |
|---|---:|---:|---:|---:|---|
| 1 | 0.00986292 | 0.04477534 | 0.07035829 | 0.02366235 | XBR |
| 2 | 0.01061103 | 0.03710953 | 0.06233477 | 0.02087226 | XBR |
| 3 | 0.00843654 | 0.04651828 | 0.04767897 | 0.01745424 | B |
| 4 | 0.00830799 | 0.04779970 | 0.03319415 | 0.01188805 | — |
| 5 | 0.00980721 | 0.04211648 | 0.06816540 | 0.02383451 | XBR |
| 6 | 0.01095108 | 0.02353219 | 0.05910384 | 0.02234973 | XBR |
| 7 | 0.00987770 | 0.04354726 | 0.04946434 | 0.02007389 | XBR |
| 8 | 0.00781902 | 0.04822591 | 0.02675529 | 0.01274181 | — |
| 9 | 0.00887687 | 0.04341224 | 0.04514923 | 0.01699072 | X |
| 10 | 0.00791713 | 0.02925111 | 0.03428462 | 0.01312228 | — |
| 11 | 0.01061115 | 0.03997019 | 0.07089659 | 0.02744009 | XBR |
| 12 | 0.00979175 | 0.05066175 | 0.06029343 | 0.02186901 | XBR |

The status counts only groups missing at least two axes. All raw scores and failure exceptions are retained in the private logs.
