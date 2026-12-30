# Independent registration verification

**Needs Role A repair.** The reference implementation fails nine of sixteen pairs in six regimes and four of five means. All nine failures exceed the cycle limit. The strong baseline passes every mean and fails three pairs. Preserve the frozen cases during repair. Investigate inverse consistency and correspondence under oblique and breathing motion first.

## Public review and freeze

The eleven public hashes match the handoff. No identity, source URL, private path or host leaks were found. The authorized imaging GPU arm64 base retains root. The public measurement definitions specify ranks, masking, derivatives, directional pooling and threshold inclusivity. I found no scoring ambiguity. I preserved the preceding review under prior-B-y6gRj6 and froze the new tests in b-controls/frozen.sha256 before opening the solution or prior grading logic. Post-freeze comparison with the pinned upstream source confirmed the CUDA neighborhood operation, multi-head expectation, pullback and velocity integration path.

## Hidden workload

Fixed seeds drive compartment geometry, texture, motion and acquisition noise. A is the material lattice. B samples the inverse smooth map with cubic intensity interpolation and nearest labels. The generator checks inverse residual below 1e-7 voxel. Translation, linear deformation and quadratic cross terms act together. Two pairs each cover oblique MR, breathing CT, MR gain bias, CT streaks, noisy MR and CT gamma response. Single pairs cover thick slices, a smaller crop, stronger nonlinear MR motion and near-stationary CT. Pitches include 0.8 and 2.2 mm. Each pair contributes 1/16 to each mean and has mandatory individual bounds.

The scorer pools directions on truth-defined tissue and internal six-neighbor masks. It uses float64 determinants including one-sided boundary derivatives, linear interface quantiles, border-replicated cycle sampling and equally weighted axial bending means. Direct scoring of all target fields passed every bound with minimum determinant above 0.917 and worst cycle below 0.000282 mm. Opposite constant translations gave zero error and an injected boundary fold gave determinant −1.

The main container uses fresh temporary inputs with only images and pitches passed to isolated Python. The grader checks four runtime hashes, native launches, tensor contracts, read-only versions, and zero-mode replay at each level. Malformed outputs, crashes and timeouts fail closed. Invalid input volumes fall outside the public contract. The worker has 510 seconds within 575 seconds of grading. Shared root access limits protection against deliberate runtime tampering.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verification seconds |
|---|---:|---:|---:|
| Oracle | 0.0 | 0 | 8.431145 |
| Nop | 0.0 | 0 | 2.896475 |

The 600 second timeout gives 71.2 times oracle duration. Oracle made 208 native launches, reserved 916455424 CUDA bytes and used 2445246464 combined bytes, leaving 57.3% GPU and 24.1% combined margin. A fresh offline Docker replay reproduced every oracle score and minimum determinant exactly.

## Discrimination

| Submission | Passed | Failed | Failed acquisition regimes | Reward |
|---|---:|---:|---:|---:|
| oracle | 10 | 10 | 6 | 0.0 |
| repeat | 10 | 10 | 6 | 0.0 |
| nop | 2 | 1 | unreached | 0.0 |
| standalone-bypass | 1 | 1 | unreached | 0.0 |
| naive | 3 | 17 | 10 | 0.0 |
| strong-competent-baseline | 17 | 3 | 2 | 0.0 |
| archived-winner | 3 | 17 | 10 | 0.0 |
| archived-lk | 3 | 17 | 10 | 0.0 |

Full runs count runtime integrity, inference and resources, 16 pairs, aggregate means and time. Early exits count only executed checks. Nop raised the starter exception. The standalone FFT translation replacement failed decoder integrity. Naive independently averages smoothed local modes. The new strong control combines normalized patch heads, robust symmetric polynomial Lucas–Kanade, gain compensation, quadratic intensity adjustment and cycle correction. It fails bias pairs 2 and 12 and gamma pair 15. The archived strong-refined and classical-lk winners both fail. Run controls with bash b-controls/run.sh from the authoring directory. Harbor outputs are copied into b-controls/oracle and b-controls/nop.

## Quantitative comparison

Margin is 100 × (limit − oracle) / limit. Negative values exceed the cap. Required margin is 15%.

| Axis | Reduction | Oracle | Strong | Limit | Oracle margin |
|---|---|---:|---:|---:|---:|
| rms | mean | 0.160310433334 | 0.052065320005 | 0.108 | -48.44% |
| rms | max | 0.24044391434 | 0.199085558298 | 0.167 | -43.98% |
| interface | mean | 0.191591404241 | 0.0705169390888 | 0.158 | -21.26% |
| interface | max | 0.301230706041 | 0.302428861227 | 0.251 | -20.01% |
| volume | mean | 0.00834470276853 | 0.00531938266391 | 0.0083 | -0.54% |
| volume | max | 0.0312746212072 | 0.0161501036117 | 0.0154 | -103.08% |
| cycle | mean | 0.000515550840781 | 0.000264609786739 | 0.000405 | -27.30% |
| cycle | max | 0.000761846498381 | 0.000631246881952 | 0.00048 | -58.72% |
| bending | mean | 0.00170024185926 | 0.00209746568003 | 0.00224 | 24.10% |
| bending | max | 0.00230844801506 | 0.00373347626412 | 0.0047 | 50.88% |

## Failed oracle pairs by zero-based index

- 0 oblique exceeded rms 0.1963271512, cycle 0.00069722531
- 1 breath exceeded rms 0.2404439143, interface 0.301230706, volume 0.03127462121, cycle 0.0007198205962
- 3 streak exceeded rms 0.190901062, cycle 0.0005730404251
- 5 gamma exceeded cycle 0.0005250734817
- 8 focal exceeded cycle 0.0005513878952
- 10 oblique exceeded rms 0.195602207, cycle 0.0005600383897
- 11 breath exceeded rms 0.2084659207, interface 0.2745234582, cycle 0.0007618464984
- 13 streak exceeded rms 0.1832410695, cycle 0.0006342942704
- 14 noise exceeded cycle 0.0005479335501
