# Round 0 engineering report

## Scope and integration

Each suite spans 120 independent four-helix systems and 17,280 transitions at a lag of 100 ps. Every system has its own soft modes, static structural ensemble, damped inertial dynamics with changes of stiffness and moving equilibrium, and a new proper observation pose per transition. The 12 regimes vary damping, well changes, point dropout, impulsive noise, diffusion strength, time bias and coherent displacement. Blocks of complete chain loss coincide with registration faults on a second chain. Increasing temporal smoothing can suppress genuine motion. A rigid reconstruction can match a frame while missing inter-chain contacts, and excessive reliance on the observed chains can degrade reconstruction of an occluded one.

This tests conditional recovery on a coarse protein phantom. It does not reproduce full atomistic simulations, neural pretraining, or the paper's reported performance. The upstream Gaussian bridge sampler generates the intermediate data on CPU. The original matcher class is extended inside the workspace. The fixed parent process pins and executes the original source prefix, checks field consistency, evaluates the upstream drift and applies the terminal update. Proper alignment uses the upstream geometry routine. The worker receives arrays for one case at a time. No endpoint labels are sent. This process separation is for scoring integrity and is not a sandbox for malicious submissions.

The oracle fits a quadratic embedding to structural samples and solves a sequence of weighted registration and temporally coupled coordinate updates. It uses robust point weights, comparisons with leave-one-chain-out poses, and a chain-level translation test. A banded solver combines adjacent observations with velocity and acceleration penalties. Per-chain rigid projection preserves geometry. The reference needs no knowledge of the exact private motion directions, transition seeds, fault labels or regime IDs.

## Mechanical checks

Harbor 0.28.0 loaded the task configuration. Validation used the required tagged ARM64 Docker image directly, offline, two CPUs and a 3 GiB cgroup with two-thread library limits. CPU execution needs no GPU reservation. The private run and validate scripts record commands. The evidence directory stores the build and complete per-regime raw logs. The fresh run changes only the seed base from 89176 to 4501239 in a temporary verifier copy after freezing the algorithm and ceilings. All 120 cases are regenerated, with independent ensembles, motion paths, poses, masks and sampled bridge noise. The same physical families are used. No frontier model trial was performed.

| Run | Reward | Verifier elapsed s | Cgroup peak MiB |
|---|---:|---:|---:|
| dev-1 | 1.0 | 21.018 | 621.80 |
| dev-2 | 1.0 | 20.775 | 621.04 |
| fresh-1 | 1.0 | 29.896 | 621.93 |
| fresh-2 | 1.0 | 23.379 | 620.95 |
| nop | 0.0 | 6.405 | 589.89 |
| standalone_bypass | 0.0 | 4.044 | 590.27 |
| decoupled_or_static | 0.0 | 10.816 | 611.29 |
| strong_competent_baseline | 0.0 | 21.017 | 623.52 |

The slowest oracle leaves 20.1× timeout headroom. Repeats match exactly for all 60 regime values and both reductions. Each oracle suite passes every discrete lock, with 120/120 well-formed field pairs, 17,280/17,280 finite and geometrically valid endpoints, and 12/12 passing regimes. The required count of violations is zero. Percentage headroom is undefined for zero-tolerance checks.

## Quantitative locks

Headroom is 100 × (ceiling − measured error) / ceiling. Worst is the maximum regime mean per axis. Contact values are fractions. The remaining values are in Å.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Frame | 0.413 | 0.33698191 | 18.41% | 0.33790468 | 18.18% |
| Pooled | Internal | 0.156 | 0.12723647 | 18.44% | 0.12765376 | 18.17% |
| Pooled | Motion | 0.201 | 0.16451526 | 18.15% | 0.16514833 | 17.84% |
| Pooled | Contact | 0.00429 | 0.00350230 | 18.36% | 0.00356999 | 16.78% |
| Pooled | Gaps | 0.18 | 0.14687100 | 18.41% | 0.15212012 | 15.49% |
| Worst | Frame | 0.459 | 0.36785416 | 19.86% | 0.36232769 | 21.06% |
| Worst | Internal | 0.165 | 0.13228418 | 19.83% | 0.13271168 | 19.57% |
| Worst | Motion | 0.216 | 0.17392948 | 19.48% | 0.17714196 | 17.99% |
| Worst | Contact | 0.00473 | 0.00378931 | 19.89% | 0.00377082 | 20.28% |
| Worst | Gaps | 0.195 | 0.15636351 | 19.81% | 0.16318296 | 16.32% |

## Control failures

The untouched starter raises at the required method. The standalone control installs a separate CLI containing the full reconstruction algorithm but leaves that method untouched. Both receive zero before numerical scoring. The static control aligns the reference directly to each visible intermediate sample. The strong control uses the correct bridge noise variance, a learned three-dimensional linear structural subspace, iterated proper pose estimation, redescending robust reweighting, a banded trajectory smoother combining both temporal neighbors, and rigid projection. Both numerical controls pass the field and geometry checks.

| Control | Frame | Internal | Motion | Contact | Gaps | Failed pooled axes |
|---|---:|---:|---:|---:|---:|---|
| decoupled_or_static | 1.23743669 | 1.00946675 | 0.48191583 | 0.02725854 | 0.99665085 | Frame, Internal, Motion, Contact, Gaps |
| strong_competent_baseline | 0.59960527 | 0.18602004 | 0.19890285 | 0.00486579 | 0.22072784 | Frame, Internal, Contact, Gaps |

| Regime | Strong control errors above the regime limits |
|---:|---|
| 0 | Frame, Internal, Gaps |
| 1 | Frame, Internal, Contact, Gaps |
| 2 | Frame, Internal, Contact, Gaps |
| 3 | Frame, Internal, Contact, Gaps |
| 4 | Frame, Internal, Gaps |
| 5 | Frame, Internal, Motion, Contact, Gaps |
| 6 | Frame, Internal, Contact, Gaps |
| 7 | Frame, Internal, Gaps |
| 8 | Frame, Internal, Gaps |
| 9 | Frame, Internal, Contact, Gaps |
| 10 | Frame, Internal, Contact, Gaps |
| 11 | Frame, Internal, Contact, Gaps |

Strong control fails at least two axes in 12/12 regimes. Per-case input labels are never part of the public smoke. See PUBLIC-HANDOFF.md for artifact digests and PROVENANCE.md for the section mapping and attribution record.
