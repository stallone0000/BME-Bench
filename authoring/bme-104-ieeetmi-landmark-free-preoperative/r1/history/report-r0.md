# Role A repair verification

## Scale and posterior observability

The repair preserves the fixed 36 acquisitions, all limits, the reference and all controls. Previous calibration used this same suite. The contract now exposes the preoperative unit material directions and the residual family. Neither estimator uses the extra field. The smoke state now has the graded mode counts. The six pooled, group and frame scores match the earlier run in oracle_dev2.txt exactly.

For the jointly clean samples, normalized descriptor blends identify barycentric weights almost surely, since any six independent continuous source vectors are linearly independent almost surely. Two clean explanations with identical hits in relative camera coordinates must therefore have the same material interpolation. In object coordinates, the difference of their interpolated displacements equals a translation plus a linear transform of the centered camera points. This includes changes of scale and rotation. All these columns together have full rank, even including the sine and cosine components for arbitrary residual phases. Consequently the motion coefficients and the camera linear map agree. Proper rotations and positive scales give the same multiplier. The CT projection bound also directly rules out a response proportional to V. No hidden-only coefficient combination survives. This argument concerns clean measurements. Performance under noise and corruption is measured empirically on the entire fixed suite.

The Docker audit in anchor-audit.log covers all 36 frames. The minimum joint count was 316, the minimum metric anchor was 1.6531045 mm and the minimum normalized singular value was 0.0019829. Maximum absolute mean range bias was 0.0013424 mm or less. Residual dilation stayed below 0.004843%, and residual displacement below 0.0104 mm per vertex. The verifier checks these generation bounds before scoring. Negative tests rejected a 0.003 V response, a 0.6 mm response on 150 unseen vertices, a 0.01 mm range offset and an extra 0.003 V residual. No thresholds were changed.

## Execution and repair

The fixed adapter lifts relative depths, computes bidirectional confidence, and fits a proper rotation and translation from weighted correspondences. The solution initializes by robust similarity sampling. It repeatedly finds front triangles, differentiates the normalized projected descriptor field and jointly estimates scale, pose and 22 motion coefficients. Structure attention adjusts local penalties. Replay invokes the upstream weighted SVD, Euler conversion and hierarchical gated flow on the numeric state. The separate verifier rasterizes both complete surfaces and checks hidden tissue, calibrated geometry and distortion. See PROVENANCE.md for the source mapping.

## ARM64 Docker

The imaging base runs offline on two CPUs without a GPU or checkpoint. build.sh passed the interface smoke. trial.sh starts a new disposable 3 GiB container per row. Times include installing the submitted methods. Peak is cgroup memory.peak.

| Run | Reward | Passed | Failed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|
| oracle_final1 | 1.0 | 50 | 0 | 14.244 | 924069888 |
| oracle_final2 | 1.0 | 50 | 0 | 14.937 | 919810048 |
| nop | 0.0 | 0 | 50 | 3.9 | 777531392 |
| standalone_bypass | 0.0 | 0 | 50 | 4.428 | 777695232 |
| decoupled_or_static | 0.0 | 1 | 49 | 7.187 | 837668864 |
| strong_competent_baseline | 0.0 | 1 | 49 | 11.362 | 840142848 |

Nop leaves the methods absent. The standalone similarity solver has no adapter integration and cannot supply a state. Static uses robust alignment and zero tissue motion. The strong control uses Role B’s robust pose, subtriangle descriptor interpolation and reweighted joint 29-parameter fit. Its group mean misses at least four axes in all 12 regimes. The two final runs, original-limit run and native oracle have identical frame and aggregate records.

## Error ceilings

Headroom equals 100 × (1 − error / ceiling). Each group and frame entry takes the largest error for that axis. Scores use full precision.

| Scope | Axis | Oracle | Limit | Headroom | Strong |
|---|---|---:|---:|---:|---:|
| Pool | Pose mm | 2.2683678180 | 2.85 | 20.41% | 2.2772449979 |
| Pool | Material mm | 0.0664417673 | 0.083 | 19.95% | 0.3726544231 |
| Pool | Visible mm | 0.0397620247 | 0.05 | 20.48% | 0.2339157632 |
| Pool | Silhouette % | 0.0027160611 | 0.0034 | 20.12% | 0.0726292418 |
| Pool | Strain % | 0.0587777079 | 0.074 | 20.57% | 0.2573658134 |
| Pool | Scale % | 0.0176915067 | 0.022 | 19.58% | 0.1056205848 |
| Worst group | Pose mm | 3.0913706194 | 3.85 | 19.70% | 3.0313058339 |
| Worst group | Material mm | 0.1028505416 | 0.13 | 20.88% | 0.5079293090 |
| Worst group | Visible mm | 0.0869406414 | 0.11 | 20.96% | 0.3262731661 |
| Worst group | Silhouette % | 0.0070854587 | 0.009 | 21.27% | 0.1064322144 |
| Worst group | Strain % | 0.0777448718 | 0.097 | 19.85% | 0.3831695795 |
| Worst group | Scale % | 0.0427988857 | 0.054 | 20.74% | 0.1468119823 |
| Worst frame | Pose mm | 4.2514649087 | 5.3 | 19.78% | 4.4202154897 |
| Worst frame | Material mm | 0.1763522029 | 0.22 | 19.84% | 0.8310632456 |
| Worst frame | Visible mm | 0.1413729867 | 0.176 | 19.67% | 0.6837223852 |
| Worst frame | Silhouette % | 0.0130690481 | 0.0165 | 20.79% | 0.1436283493 |
| Worst frame | Strain % | 0.1334433292 | 0.167 | 20.09% | 0.6338843468 |
| Worst frame | Scale % | 0.0696992734 | 0.087 | 19.89% | 0.3302744850 |

## Hard checks

All 36 numeric states passed integrity, shape, finite-value, transform and coefficient bounds. All 36 meshes passed geometry safety checks. These are binary gates. repair-audit.log records the extrema.

| Check | Observed | Requirement |
|---|---:|---:|
| Minimum axial depth mm | 158.934 | ≥105 |
| Edge ratio range | 0.88213–1.13603 | 0.52–1.64 |
| Minimum normal cosine | 0.98933 | ≥0.59 |
| Minimum rendered pixels | 8463 | ≥1 |
| Minimum distinct support | 199 | ≥12 |
| Maximum covariance condition | 56.294 | ≤100000 |
| Minimum weight sum | 248.79 | ≥1 |
| Maximum absolute mode coefficient | 1.820 | ≤4 |

## Strong control group failures

- oblique — material, visible, silhouette, strain, scale
- low_scale — material, visible, silhouette, strain, scale
- high_scale — material, visible, silhouette, strain, scale
- inverted — material, visible, silhouette, strain, scale
- clipped — material, visible, silhouette, strain, scale
- instrument — material, visible, silhouette, strain, scale
- dropout — material, visible, silhouette, strain, scale
- decoys — material, visible, silhouette, strain, scale
- range_spikes — material, visible, silhouette, strain
- drift — material, visible, silhouette, strain, scale
- focal_load — material, visible, silhouette, strain, scale
- combined — material, visible, silhouette, strain, scale

## Native Harbor

Harbor 0.28.0 job records are in harbor.PMv243. Oracle scored 1.0 with 50/50 checks and no exception. Its verifier took 15.983630 seconds, giving 37.54× timeout coverage at 600 seconds. Nop scored 0.0. The full task digest inventory is repair.sha256. PUBLIC-HANDOFF.md lists the public subset.

