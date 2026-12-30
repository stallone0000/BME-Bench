# Role A engineering report

## Fit and architecture

The experiment targets the intermediate CT tokenizer. The official module runs directly in PyTorch with no downloaded weights. The paper's report decoder, GREEN evaluator, SFT and preference training are outside this reduced task. The synthetic benchmark makes no clinical efficacy claim. See PROVENANCE.md for the section map and commit.

Each case starts with a 3D HU phantom containing a soft-tissue envelope, vertebral structure, vessels, lung or abdominal compartments and focal structures. Voxel coordinates and four CT windows go through patch formation, then the vendored relative spatial and through-slice attention layers. Each slab is paired with 96 embedded questions and per-question scale budgets. Positive and negative question directions probe both ends of spatial and radiodensity contrasts. The generator varies location, scan noise and question directions on different seeds. Each hidden regime is a separate scan. The stress suite uses the same physical regimes with independent realizations.

The solver edits the actual svr and tta modules. A field over all frames goes through the adapted global differentiable selector. Only 24 barycentres carry independent information. The 12 pair and 6 quartet means reuse those same entries, so slot order affects the coarse reads. The positive prior reserves mass for each resolution. The retained cross-attention primitive uses those priors without an extra value projection. Changing a coefficient can improve local attenuation yet shift the spatial centroid, log normalizer and local query response at multiple resolutions.

The scorer validates the fixed prefixes and operators by hash, loads them alone in a separate namespace and runs the submitted extensions in a child interpreter. It reconstructs the memory independently. The readout must match an autograd reference for all outputs and a mixed reverse derivative through the entire pack and read path. Scoring uses independently reconstructed values. The standalone control computes a correct dense readout and verifies its derivative, but it cannot populate the required upstream interfaces.

The reference initializes five density-weighted clusterings, pairs nearby clusters hierarchically, and minimizes a joint mixed-moment objective. Analytic reverse gradients drive conditional support refinement. The working sets admit low-directional-derivative patches and reoptimize nonnegative weights and mass logits together. A final correction rebalances the four errors. The deployed response evaluates the upstream reader and its differentiable centred cross moment. An independent 32-direction audit of the shared objective found maximum scaled gradient discrepancy 1.20e−9 and metric discrepancy 1.12e−16 or less (logs/gradients).

## Frozen acceptance gates

Percent headroom is 100 × (limit − measured error) / limit. The pooled statistic is the mean of scan RMS values and the worst statistic is their maximum. A failure of either lock scores zero. Values below are rounded for display.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Mean | Log evidence | 0.00585 | 0.004632972 | 20.80% | 0.004661302 | 20.32% |
| Mean | Location | 0.00730 | 0.005828476 | 20.16% | 0.005937446 | 18.67% |
| Mean | Attenuation and windows | 0.00494 | 0.003860567 | 21.85% | 0.004145225 | 16.09% |
| Mean | Query sensitivity | 0.00645 | 0.005212620 | 19.18% | 0.005241172 | 18.74% |
| Maximum | Log evidence | 0.00685 | 0.005613992 | 18.04% | 0.005206613 | 23.99% |
| Maximum | Location | 0.00803 | 0.006510517 | 18.92% | 0.006644052 | 17.26% |
| Maximum | Attenuation and windows | 0.00580 | 0.004576130 | 21.10% | 0.004681960 | 19.28% |
| Maximum | Query sensitivity | 0.00728 | 0.005584366 | 23.29% | 0.005682110 | 21.95% |

All four reference runs passed all 12 interface checks. These are exact gates with no numerical slack percentage for the discrete dimensions. There are 24 slots, 42 pooled entries, 8 output channels and 4 derivative directions. Every logit is finite and inside its allowed interval. The three forward tensors and five cotangent gradients must match at absolute 2e−9 plus relative 2e−8 per element. No loss of a scan or broken gradient is allowed.

## Controls

| Submission | Score | Pooled misses | Failing scans | Reason |
|---|---:|---:|---:|---|
| nop | 0.0 | n/a | interface | Starter raises at calibration |
| standalone_bypass | 0.0 | n/a | interface | Dense standalone predictions cannot replace either extension |
| decoupled_or_static | 0.0 | 4/4 | 12/12 | Static clustered cells with size priors |
| strong_competent_baseline | 0.0 | 3/4 | 11/12 | Three-start full coupled fit on fixed candidate sets |

Both numerical controls implement the full differentiable response and pass the mechanical gates. The strong baseline uses salience-weighted k-means++ with 20 Lloyd updates, two levels of distance-based pairing, 72 nearest and 48 global patch candidates per slot, and joint L-BFGS-B over selection logits and all scale priors. Each of three starts receives up to 1440 iterations with exact gradients for all four axes. It keeps the best joint objective. The reference can bring in new support as readout errors evolve.

| Submission and lock | Log evidence | Location | Attenuation and windows | Sensitivity |
|---|---:|---:|---:|---:|
| decoupled_or_static mean | 0.297674779 | 0.079616834 | 0.035527382 | 0.020052498 |
| decoupled_or_static maximum | 0.324051382 | 0.087197220 | 0.044278742 | 0.021297880 |
| strong_competent_baseline mean | 0.006427702 | 0.008408928 | 0.005582791 | 0.006283233 |
| strong_competent_baseline maximum | 0.007620599 | 0.010126361 | 0.006613030 | 0.007190085 |

The strong solver exceeded at least one ceiling on 11 scans and at least two on 5. The table lists its scan RMS values. E, L, A and J refer to the columns in order.

| Scan | E | L | A | J | Misses |
|---|---:|---:|---:|---:|---|
| 00 Contrast-enhanced lung slab | 0.006603969 | 0.008955550 | 0.004788163 | 0.006381790 | L |
| 01 Low dose, density drift | 0.007186678 | 0.007601874 | 0.004805335 | 0.006030766 | E |
| 02 Thick sections with respiratory displacement | 0.007561097 | 0.010126361 | 0.005818777 | 0.007073080 | E L A |
| 03 High contrast and calcification | 0.006682943 | 0.008035948 | 0.006112847 | 0.006669719 | L A |
| 04 Unilateral dependent fluid | 0.005451916 | 0.007841662 | 0.004876018 | 0.005379504 | none |
| 05 Spinal hardware and bright streaks | 0.006999967 | 0.009089552 | 0.004944317 | 0.006372856 | E L |
| 06 Off-centre opacities and fluid | 0.005673647 | 0.008759578 | 0.006613030 | 0.006685081 | L A |
| 07 Reduced aeration with HU drift | 0.005764992 | 0.007883397 | 0.006032226 | 0.006633576 | A |
| 08 Contrast abdomen with high-density focus | 0.007620599 | 0.008689862 | 0.006550175 | 0.007190085 | E L A |
| 09 Low-dose abdomen with streaks and drift | 0.005720528 | 0.008151902 | 0.005250769 | 0.005611708 | L |
| 10 Abdominal motion and metal | 0.006057983 | 0.007477425 | 0.006083653 | 0.005663783 | A |
| 11 Off-centre moving thoracoabdominal slab | 0.005808108 | 0.008294025 | 0.005118184 | 0.005706847 | L |

## Reproduction and resources

Build the environment with the exact tag `bmebench-a-bme-198-miccai-2-tokenizer-differentiable:dev`. Run `./verify.sh dev1 dev2 stress3 stress4 nop standalone_bypass decoupled_or_static strong_competent_baseline` from this directory. The private run.sh uses disposable ARM64 containers, two CPUs, all four thread variables set to two, network disabled and 3 GiB RAM with no extra swap. The task declares 4096 MB as specified. An internal BLAS limit of one thread avoids overhead on the tiny optimization matrices. No GPU was requested or used. The driver makes no network calls. The 600 second limit is for the whole verifier. Timing is recorded for engineering validation only.

Dev uses seed 15984. Preliminary seeds 9367251 and 37619541 informed calibration. On 37619541, worst sensitivity had only 13.9% margin at 0.00705. Final limits allow 0.00728 for that maximum and also adjust the pooled and maximum location and maximum attenuation allowances. The final independent seed 56384719 was run after freezing these limits. Both pairs reproduced all twelve scan rows and the full printed pooled and maximum metrics exactly. Times are elapsed seconds inside grade.verify, including child startup. Peak memory comes from the container memory.peak counter.

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 53.87 | 11.1× | 791.7 |
| dev2 | 1.0 | 40.63 | 14.8× | 786.9 |
| stress3 | 1.0 | 44.54 | 13.5× | 785.7 |
| stress4 | 1.0 | 41.88 | 14.3× | 791.2 |

Logs under logs/ contain all measured scan errors. Grading uses unrounded values. PUBLIC-HANDOFF.md freezes the solver tree. Tests and the solution stay outside the image. The control results establish separation from the tested solvers. No blind frontier-model trial was run in Role A.
