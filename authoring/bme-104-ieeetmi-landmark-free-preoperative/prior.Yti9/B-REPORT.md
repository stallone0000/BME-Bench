# Independent verification report

**Return for repair.** The independent classical solver earned 1.0 on all 49 checks. Three of four negative controls failed. The strong solver cleared every group and every pooled limit, so the required separation across at least two regimes is absent. This finding applies to the frozen independent acquisitions.

## Public boundary and isolation

All initial public hashes matched the handoff. The public text contained no identifying source or host details. The ARM64 imaging base inherits root. The public contract specifies offline CPU inference, with zero GPUs reserved. I set the previously omitted allow_internet field to false and refreshed the handoff hash. Harbor 0.28.0 resolved this to no-network. The host CLI fell back to its local cost map after a remote lookup failed. Verification itself used only local dependencies.

The adapter retains camera lifting, bidirectional confidence, determinant-corrected Procrustes, Euler rotation and gated hierarchical displacement from the upstream system. I checked the pinned source locations against the private grounding record. The synthetic model boundary and safety metrics are explicit. I found no blocking ambiguity.

I moved the previous tests aside unread and froze the independent files before starting the oracle. The manifest in b-controls/freeze.sha256 still matches. Harbor copies the verifier into the main container. It checks the fixed files by digest and runs a clean copy of regular Python modules under UID 65534. The worker sees shuffled raw inputs. The parent accepts fixed-length numbers only and replays the fixed operators independently. Exceptions, nonfinite data, invalid support, unsafe geometry, incomplete output and timeouts fail closed. The worker has 480 seconds. The monitor samples cgroup anonymous and shared memory every 40 ms against 3 GiB. Shorter spikes can escape sampling. The single batch does not prove determinism across repeated runs.

## Acquisitions and measurements

The fixed seed 295833 is combined with group and replicate indices. Each group contains meshes with 1000, 1291 and 1600 vertices. The 12 equally weighted groups cover both scale endpoints, oblique views, large roll, clipping, retractor occlusion, dropout, correlated depth drift, speckle with gross outliers, descriptor aliases, compression and focal motion. All groups include residual motion beyond the supplied modes. Each frame contributes equally to the pooled mean.

A two-sided perspective depth buffer provides first-hit triangle identities and barycentric descriptor weights. Clean truth passed all 36 self-comparisons within 1e-10. Scoring includes hidden tissue, symmetric visible distances, full clean masks, unique-edge strain and scale. Depth, edge ratios, nondegenerate faces and rotated normal cosines are mandatory. These phantom checks do not establish clinical safety.

## Controls and native runs

| Run | Reward | Passed | Failed | Harbor verification seconds | Harbor exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 49 | 0 | 14.511891 | 0 |
| nop | 0.0 | 0 | 49 | 4.495364 | 0 |
| standalone-bypass | 0.0 | 0 | 1 | — | — |
| static | 0.0 | 0 | 49 | — | — |
| strong-competent-baseline | 1.0 | 49 | 0 | — | — |

The 600 s verifier budget is 41.35 times the oracle verification interval. Oracle worker time was 10.537 s and sampled peak memory was 910827520 bytes. Native trial records are under synth/b-verify-jobs/bme-104-ieeetmi-landmark-free-preoperative-{oracle,nop}. The private scripts native.sh and run.sh in b-controls reproduce the native pair and three additional offline Docker controls from the repository root.

The starter returned no valid estimates. The standalone replacement failed the adapter hash before scoring. The static control estimated robust similarity and held both displacement layers at zero. The strong solver used robust similarity, adjacent-triangle descriptor interpolation and iteratively reweighted joint least squares over pose, scale and all 22 deformation coefficients. It used no truth or case identifiers. It needed neither dense depth refinement nor explicit silhouette optimization.

## Error limits and margins

Each row gives the pooled mean, largest group mean or largest frame error. Margin is 100 times one minus the oracle value divided by the limit. Comparisons used unrounded values.

| Scope | Metric | Oracle | Strong | Maximum | Oracle margin |
|---|---|---:|---:|---:|---:|
| Pooled | Initial mm | 2.63061901080543 | 2.7498426182747564 | 5.32 | 50.55% |
| Pooled | Material mm | 0.3888975040151157 | 0.6995598066727998 | 1.88 | 79.31% |
| Pooled | Visible mm | 0.1717381492715115 | 0.40719692496946674 | 1.06 | 83.80% |
| Pooled | Silhouette % | 0.045600570673480036 | 0.17145643229451324 | 0.181 | 74.81% |
| Pooled | Strain % | 0.35688959492727795 | 0.4910275780119336 | 1.22 | 70.75% |
| Pooled | Scale % | 0.04757586602973867 | 0.12392376746372324 | 0.605 | 92.14% |
| Group | Initial mm | 4.100824888220316 | 4.378589299747493 | 10.5 | 60.94% |
| Group | Material mm | 0.4977204556732822 | 1.1857719782553433 | 3.74 | 86.69% |
| Group | Visible mm | 0.27516090424690526 | 0.715885193212114 | 2.29 | 87.98% |
| Group | Silhouette % | 0.06409317580270783 | 0.22390992329771597 | 0.34 | 81.15% |
| Group | Strain % | 0.4207920086125711 | 0.6371219577365307 | 1.93 | 78.20% |
| Group | Scale % | 0.09692762037617486 | 0.26778040680354165 | 1.41 | 93.13% |
| Frame | Initial mm | 5.101190309936698 | 5.8032490495732425 | 13.9 | 63.30% |
| Frame | Material mm | 0.6877470926192899 | 1.6624344725511397 | 5.14 | 86.62% |
| Frame | Visible mm | 0.4106699747227072 | 1.0271787182517957 | 3.49 | 88.23% |
| Frame | Silhouette % | 0.09091302653794209 | 0.26303204208513176 | 0.432 | 78.96% |
| Frame | Strain % | 0.6402026150251996 | 0.9305970820665515 | 2.19 | 70.77% |
| Frame | Scale % | 0.16811120111093203 | 0.3777187161722928 | 2.05 | 91.80% |

Every oracle margin exceeds 15% and also exceeds the preferred 15–24% band. The broad margins and successful classical fit point to an underchallenging acquisition distribution for these public limits. Recalibrate the acquisition difficulty and public thresholds together on separate development data, especially the reliability of descriptor interpolation and the observability of hidden tissue. Recheck the full solver against a new blind suite. The frozen suite and public limits were left unchanged after seeing outcomes.
