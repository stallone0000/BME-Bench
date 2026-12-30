# Round 4 registration repair

## Failure and repair

Role B's archived strong estimator passed all 308 comparisons on the old independent suite. It could propagate the final exposed phase without learning how the patient responded to load. Its largest matched error ratio of 1.034685 could not separate it from an oracle with 15% headroom. The material, bed, lift and strain ceilings are unchanged.

In the revised phantom a patient's two traction directions have a fixed, unknown orthogonal response in three phase coordinates. The phase at an acquisition includes the preceding load response. The first acquisition starts unloaded. Changes in that response combine with pressure, motion, the bed and a common phase advance. The effect of load changes telescopes, so the two independent unit probes identify the two directions relative to the unloaded acquisition. The last exposed phase alone cannot identify either the unloaded phase or both directions. The full-turn separation guarantee excludes an alternative of the same norm. If any turn index has magnitude two or more, the triangle inequality gives norm at least 4π − 4.25, so the fixture check covers all relevant alternatives.

This preserves the exposed bed and sampling quality. In covered views the quadratures lie in the span of the visible displacement modes, but their extensions into hidden tissue differ. A wrong decomposition can have good visible lift and poor material accuracy. The suite retains oblique views, extreme scale, dropout, spikes, tool coverage, rapid motion, calibration drift, decoys, reversal and combined stress. Two patients per regime each contribute three exposed and three covered acquisitions. The initial ceiling follows the rigid placement floor of these meshes. The increment ceiling follows the changed inter-epoch wave correlation. Both were calibrated on development and pilot data before the fresh draw.

## Execution and oracle

The fixed adapter lifts depth and computes bidirectional confidence. It recovers the proper rigid pose from the submitted nominations and weights, then composes the corrected rotation and gated two-level warp. The verifier checks the fixed bytes and replays the registration with its own state from numeric packets. Re-extracting the pinned operators matched the released SHA-256 in r4/integrity.log. PROVENANCE.md records the paper and source boundaries. Only synthetic registration is tested. The phase response is a benchmark extension with no clinical validation.

The reference fits the two exposure geometries jointly with sensor bias, rate and scale. It starts from descriptor hypotheses and robust local blends, then uses sparse surface constraints during initialization and full-resolution constraints with descriptor derivatives for refinement. It estimates bed compliance from nonlinear force and relaxation history. It fits wave quadratures on exposed tissue, resolves full turns using unit-load response magnitude, projects the fitted directions onto orthogonal columns and estimates the common phase on the circle. Covered views use the transported response before estimating visible motion. It uses no private labels, seed IDs or future observations.

## Docker verification

Run bash r4/verify.sh from this authoring directory. Set t to the absolute task directory and run python3 r4/audit.py to check the receipts. The exact ARM64 image tag and mounts are in r4/trial.sh. The smoke run confirmed UID 0. The estimator runs as UID 65534 with networking disabled, two CPU cores, no GPU and zero VRAM. All tests enter the disposable containers separately from the image. Times include installation and test.sh. The peak column uses the cgroup high-water mark. The worker and replay memory gate uses anonymous, shared and kernel bytes.

| Run | Reward | Passed | Failed | Wall s | Peak bytes |
|---|---:|---:|---:|---:|---:|
| dev | 1.0 | 308 | 0 | 75.745 | 965558272 |
| repeat | 1.0 | 308 | 0 | 71.512 | 972460032 |
| fresh | 1.0 | 308 | 0 | 72.215 | 965410816 |
| fresh2 | 1.0 | 308 | 0 | 52.299 | 966094848 |
| nop | 0.0 | 0 | 1 | 22.120 | 816959488 |
| standalone_bypass | 0.0 | 0 | 1 | 4.401 | 335634432 |
| decoupled_or_static | 0.0 | 122 | 186 | 44.436 | 869670912 |
| harmonic-b3 | 0.0 | 184 | 124 | 115.134 | 971030528 |
| strong_competent_baseline | 0.0 | 184 | 124 | 130.422 | 963280896 |
| three-probe | 0.0 | 184 | 124 | 93.596 | 974774272 |

The 600 s verifier budget is 7.92 times the slowest oracle. Four runs passed all 120 geometry checks, execution and memory plus 186 continuous comparisons each. Both pairs produced identical frame scores and decisions. The private audit recomputed every mean from the frame vectors to within 1e-12. Development uses 718419 and the independent draw uses 730583638, each with a patient stride of 103. The independent draw was generated after selecting the thresholds. Its clean reference was checked against the acquisition guarantees before oracle scoring. The fresh run changes only the base seed in the streamed tests. The exact-command strain maxima across patients were 0.268541% and 0.268500%. Increment maxima were 0.105616 and 0.102674 mm rounded up. See r4/cal.log, r4/fresh-cal.log and r4/final-floor.log. After removing active displacement, translation and sensor columns the minimum normalized singular value of the six exposed quadrature fields exceeded 0.329 across both suites.

## Accuracy

Every one of the 186 comparisons per oracle run had at least 15% headroom. Each entry gives the pooled mean or largest group mean. Margins use 100 × (1 − error / ceiling). Strain is in percent and other errors are in mm. The two right columns show the archived single-probe and new three-probe controls.

| Scope | Metric | Ceiling | Dev | Margin | Fresh | Margin | Single | Three |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pool | initial | 0.63 | 0.50890558 | 19.22% | 0.49044208 | 22.15% | 0.50890463 | 0.50889769 |
| Pool | material | 0.11 | 0.08780466 | 20.18% | 0.08754753 | 20.41% | 0.44077027 | 0.38794330 |
| Pool | bed | 0.085 | 0.06755278 | 20.53% | 0.06754395 | 20.54% | 0.34790790 | 0.30335297 |
| Pool | lift | 0.0825 | 0.06635588 | 19.57% | 0.06607257 | 19.91% | 0.06885989 | 0.06826939 |
| Pool | strain | 0.325 | 0.25684364 | 20.97% | 0.25422673 | 21.78% | 0.65857723 | 0.58453979 |
| Pool | increment | 0.113 | 0.09289130 | 17.80% | 0.08626296 | 23.66% | 0.26991197 | 0.22146933 |
| Regime | initial | 0.68 | 0.54303449 | 20.14% | 0.52234214 | 23.18% | 0.54299993 | 0.54299855 |
| Regime | material | 0.112 | 0.08835345 | 21.11% | 0.08805852 | 21.38% | 0.52990368 | 0.47035971 |
| Regime | bed | 0.0865 | 0.06793517 | 21.46% | 0.06778141 | 21.64% | 0.41443958 | 0.35354392 |
| Regime | lift | 0.0835 | 0.06712384 | 19.61% | 0.06661008 | 20.23% | 0.07345466 | 0.07031915 |
| Regime | strain | 0.333 | 0.26143568 | 21.49% | 0.26399711 | 20.72% | 0.80470723 | 0.63861732 |
| Regime | increment | 0.122 | 0.09792123 | 19.74% | 0.09742269 | 20.15% | 0.33682576 | 0.24863270 |
| Patient | initial | 0.71 | 0.55921878 | 21.24% | 0.54800612 | 22.82% | 0.55872128 | 0.55833792 |
| Patient | material | 0.114 | 0.08860283 | 22.28% | 0.08830655 | 22.54% | 0.62022744 | 0.51368970 |
| Patient | bed | 0.088 | 0.06810080 | 22.61% | 0.06817864 | 22.52% | 0.48609870 | 0.37929069 |
| Patient | lift | 0.085 | 0.06762194 | 20.44% | 0.06740621 | 20.70% | 0.07706819 | 0.07342182 |
| Patient | strain | 0.34 | 0.26838852 | 21.06% | 0.26897848 | 20.89% | 0.90087651 | 0.68379867 |
| Patient | increment | 0.132 | 0.10548131 | 20.09% | 0.10266407 | 22.22% | 0.37873956 | 0.27069168 |

## Control interpretation

Nop reaches the missing method and the separate SVD program replaces the fixed engine. Both abort on the first execution check. Static fits a robust rigid pose with zero deformation. Harmonic and strong are byte-identical copies of B's archived harmonic and single-probe implementations. The additional three-probe control uses the full joint numerical solver with all three exposed fits, minimum-angle circular differences, orthogonal projection and circular averaging. It estimates the new response but misses full rotations. All four numerical controls complete the full replay and pass the geometry, execution and memory checks. The table lists failed regime means for the two strongest controls.

| Regime | Single | Three |
|---|---|---|
| oblique | material, bed, strain, increment | material, bed, strain, increment |
| scale | material, bed, strain, increment | material, bed, strain, increment |
| dropout | material, bed, strain, increment | material, bed, strain, increment |
| spikes | material, bed, strain, increment | material, bed, strain, increment |
| tool | material, bed, strain, increment | material, bed, strain, increment |
| slew | material, bed, strain, increment | material, bed, strain, increment |
| drift | material, bed, strain, increment | material, bed, strain, increment |
| decoys | material, bed, strain, increment | material, bed, strain, increment |
| reversal | material, bed, strain, increment | material, bed, strain, increment |
| combined | material, bed, strain, increment | material, bed, strain, increment |

The final receipts are r4/final-*.json and their matching logs. The source manifest is r4/freeze.sha256. Earlier unprefixed receipts are calibration runs.
