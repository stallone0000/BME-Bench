# Round 0 engineering report

**bme-244-neurips-sctrilemma-balancing-ident** · T05_CSB · compbio-gpu base, CPU execution

## Scope and grounding

The intervention is the scientific unit under test. The upstream encoder, posterior, pooling and dual-route decoder operate on every scored cell. The user extends the actual model class in panel/vae.py. A separate scoring process instantiates the immutable prefix and checks the hashes of model code, calibration and weights. It reconstructs the tokens itself, adds only bounded, zero-mean memory changes and computes both readouts. A file dropped alongside an untouched model has no effect. The child receives only cohort inputs over a pipe. The grader does not accept submitted scores, target labels, final embeddings or an independent expression head. Process separation protects the normal scoring path and is not a security boundary against a malicious container root.

The upstream training scale is out of scope. The private train.py fits a 24-wide four-token model with two encoder blocks, one decoder block and four heads, on 16,000 simulated single cells grouped into 200 donors. Seed 9236, 2,400 updates of 64 cells, eight donor pseudo-bulk centroids, ZINB loss and conditional KL with a 500-step warmup to 0.004. The supplied 156,154-byte checkpoint is frozen in the image. No test-time weight updates, external data, foundation checkpoint or CUDA device are needed. See train.log and PROVENANCE.md for details and the limits of this adaptation.

The private routing_check.py trace on one development cohort measures clean profile versus decoded fraction correlation 0.99292. Replacing four-token memory with the broadcast mean preserves the pool exactly but changes reconstructed fractions by 0.48195 in mean per-cell L1. Disabling query modulation changes that readout by 0.46516. Removing expression dependence changes posterior tokens by 2.79057 RMS. See final/routing.log. These are mechanism checks, separate from the oracle scores.

## Inference experiment

Each suite has 12 regimes × 3 independent cohorts × 1,152 cells, 41,472 cells in all. A cohort has 8 paired donors, two conditions, two sublibraries per condition and 72 measured genes. The latent clean profile mixes related lineage effects, shared and private response programs and gene residuals. The acquisition process adds block-specific ambient RNA, block and donor capture, partial probe loss, cell-specific capture coupled to a transcriptional axis, variable depth, negative-binomial sampling and dropout. Cell order is permuted. Low-count standards, empty controls and noisy traces leave individual cell states and capture parameters unresolved.

The families emphasize capture, contamination, depth loss, excess zeros, lineage skew, state shift, heterogeneous efficiency, biological and technical axis alignment, probe attrition, count overdispersion, combined interference and abrupt sublibrary switches. Severity vectors are private in tests/phantom.py. Each component varies over cells or sublibraries. The only public fixture checks shapes and imports. The panel calibration is an assay input without any evaluation cases.

The reference alternates block gain updates with regularized per-cell inference of three activities and exposure. It estimates structural-zero responsibilities and profiles library mass, then refines candidate lineage probabilities with paired-sample composition and state estimates. It averages uncertain hypotheses and uses gradients through the frozen decoder to adjust zero-mean token memory. Lineage smoothing helps angular identity but can erase individual state, technical correction can remove biological response, and the expression readout must retain within-donor contrasts.

The stronger control also updates block gains, fits activity and exposure by robust iteratively reweighted Fisher steps, uses all six lineage candidates with a variance-stabilized distance and abundance priors, averages alternatives and refines decoder memory. Its robust count treatment differs from explicit inference over missing captures. The static control independently corrects for standards, exposure and ambient estimates and shrinks to a nearest anchor. The standalone control supplies a valid free-standing estimator without changing the required model. The starter raises its original exception.

## Calibration and replication

The development seed is 12784. An initial exploratory comparison at seed 9932251 exposed excessive variation in a cross-donor contrast. The final metric measures paired condition effects within donor and lineage. The first stress seed 76194923 was first drawn after the estimator and paired measurement were fixed. It changes every cohort without changing family definitions. On that check, the largest paired contrast error reached 0.208409, leaving only 11.3% relative to an initial 0.235 cap. The final worst contrast cap is 0.250 to preserve the required margin. This is a calibration adjustment using the stress result. No inference parameters, phantoms, seeds or pooled thresholds changed in response. All controls and both repeats of both suites were rerun at the final settings. A further independent suite, blind seed 45390278, was generated only after this last adjustment. No tuning followed that check.

Headroom is 100 × (ceiling − error) / ceiling. Worst is the maximum of the 12 regime means for each axis. The two locks are applied separately without rounding.

| Lock | Axis | Ceiling | Dev | Margin | Stress | Margin | Blind | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | Identity | 0.1125 | 0.0916815 | 18.51% | 0.0896345 | 20.32% | 0.0915898 | 18.59% |
| pooled | State | 0.059 | 0.0481317 | 18.42% | 0.0473101 | 19.81% | 0.0480763 | 18.51% |
| pooled | Context | 0.0209 | 0.0170548 | 18.40% | 0.0166051 | 20.55% | 0.0167261 | 19.97% |
| pooled | Expression | 0.0915 | 0.0747929 | 18.26% | 0.0735443 | 19.62% | 0.0742151 | 18.89% |
| pooled | Contrast | 0.185 | 0.1513687 | 18.18% | 0.1461017 | 21.03% | 0.1448696 | 21.69% |
| worst | Identity | 0.148 | 0.1206670 | 18.47% | 0.1223491 | 17.33% | 0.1233455 | 16.66% |
| worst | State | 0.073 | 0.0590828 | 19.06% | 0.0597769 | 18.11% | 0.0602062 | 17.53% |
| worst | Context | 0.0265 | 0.0222310 | 16.11% | 0.0209706 | 20.87% | 0.0203478 | 23.22% |
| worst | Expression | 0.106 | 0.0864859 | 18.41% | 0.0868913 | 18.03% | 0.0866590 | 18.25% |
| worst | Contrast | 0.25 | 0.1953184 | 21.87% | 0.2084091 | 16.64% | 0.1984654 | 20.61% |

All three suites passed every discrete check in all 36 calls per run. These are binary gates without percentage slack. The checks cover the model prefix and frozen files, method invocation, return types, dimensions, finiteness, composition nonnegativity and conservation, token RMS and mean constraints, positive decoded mass and finite scores. The oracle's RMS projection radius 0.245 protects the hard 0.25 bound. No biological error is waived by those checks.

| Run | Reward | Verifier seconds | Cgroup peak MiB |
|---|---:|---:|---:|
| dev1 | 1.0 | 39 | 1219.9 |
| dev2 | 1.0 | 29 | 1225.4 |
| unseen1 | 1.0 | 39 | 1223.3 |
| unseen2 | 1.0 | 30 | 1225.0 |
| blind1 | 1.0 | 26 | 1201.6 |
| blind2 | 1.0 | 25 | 1228.1 |

Per-regime and pooled floating-point scores match exactly across the two repeats of each suite. Wall time includes interpreter startup in test.sh and is measured to whole seconds, excluding installation and smoke. Slowest oracle 39 s, timeout ratio 15.38×. Maximum cgroup peak across oracle and controls 1.199 GiB, VRAM zero. Each manual run used --rm, two CPUs, all four thread limits at two, --memory=3g and --network none. The Harbor 0.28.0 task parser accepts the supplied 4096 MB, 8192 MB storage, two CPUs and zero GPU slots. Tests ran via Docker directly. No hosted agent trial or end-to-end Harbor job was run.

## Mechanical controls

| Submission | Reward | Pooled failures or entry failure | Regimes over a cap | Regimes over ≥2 caps |
|---|---:|---|---:|---:|
| nop | 0.0 | missing model implementation | n/a | n/a |
| standalone_bypass | 0.0 | missing model implementation | n/a | n/a |
| decoupled_or_static | 0.0 | Identity, State, Context, Expression, Contrast | 12 | 12 |
| strong_competent_baseline | 0.0 | Identity, State, Expression | 7 | 7 |

### Strong control

| Regime | Identity | State | Context | Expression | Contrast | Failed axes |
|---|---:|---:|---:|---:|---:|---|
| capture | 0.151812 | 0.073768 | 0.018632 | 0.103324 | 0.153763 | Identity, State |
| ambient | 0.178913 | 0.085610 | 0.025051 | 0.120329 | 0.186953 | Identity, State, Expression |
| thin | 0.090006 | 0.049758 | 0.015300 | 0.076287 | 0.155278 | pass |
| censor | 0.200276 | 0.094153 | 0.023757 | 0.130809 | 0.182768 | Identity, State, Expression |
| imbalance | 0.175314 | 0.084022 | 0.024036 | 0.115537 | 0.164520 | Identity, State, Expression |
| state | 0.095182 | 0.050144 | 0.017086 | 0.079702 | 0.196754 | pass |
| efficiency | 0.108023 | 0.054134 | 0.015281 | 0.079799 | 0.145208 | pass |
| aliased | 0.078917 | 0.043790 | 0.012167 | 0.069775 | 0.118697 | pass |
| lostProbes | 0.168777 | 0.079328 | 0.020463 | 0.109587 | 0.157730 | Identity, State, Expression |
| noisy | 0.107681 | 0.056971 | 0.015748 | 0.085237 | 0.149735 | pass |
| mixed | 0.185299 | 0.088549 | 0.027877 | 0.124325 | 0.211728 | Identity, State, Context, Expression |
| switch | 0.185827 | 0.089548 | 0.024744 | 0.126175 | 0.201849 | Identity, State, Expression |
| pooled | 0.143836 | 0.070815 | 0.020012 | 0.101740 | 0.168749 | Identity, State, Expression |

### Static control

| Regime | Identity | State | Context | Expression | Contrast | Failed axes |
|---|---:|---:|---:|---:|---:|---|
| capture | 0.175047 | 0.094582 | 0.043033 | 0.127081 | 0.287654 | Identity, State, Context, Expression, Contrast |
| ambient | 0.193046 | 0.102844 | 0.047215 | 0.137573 | 0.298877 | Identity, State, Context, Expression, Contrast |
| thin | 0.146725 | 0.084889 | 0.038627 | 0.113715 | 0.325556 | State, Context, Expression, Contrast |
| censor | 0.206927 | 0.106431 | 0.040547 | 0.140925 | 0.307202 | Identity, State, Context, Expression, Contrast |
| imbalance | 0.188501 | 0.098870 | 0.041406 | 0.132626 | 0.274501 | Identity, State, Context, Expression, Contrast |
| state | 0.142557 | 0.085029 | 0.048685 | 0.127233 | 0.483683 | State, Context, Expression, Contrast |
| efficiency | 0.144034 | 0.083751 | 0.040181 | 0.115529 | 0.288336 | State, Context, Expression, Contrast |
| aliased | 0.119814 | 0.075067 | 0.037517 | 0.110077 | 0.277110 | State, Context, Expression, Contrast |
| lostProbes | 0.187641 | 0.099756 | 0.045577 | 0.135073 | 0.306298 | Identity, State, Context, Expression, Contrast |
| noisy | 0.145275 | 0.083662 | 0.039042 | 0.116736 | 0.316706 | State, Context, Expression, Contrast |
| mixed | 0.206738 | 0.108522 | 0.052089 | 0.145840 | 0.376658 | Identity, State, Context, Expression, Contrast |
| switch | 0.197835 | 0.105626 | 0.050291 | 0.141820 | 0.376725 | Identity, State, Context, Expression, Contrast |
| pooled | 0.171178 | 0.094086 | 0.043684 | 0.128686 | 0.326609 | Identity, State, Context, Expression, Contrast |

## Reproduction

Build the environment as bmebench-a-bme-244-neurips-sctrilemma-balancing-ident:dev. In this private folder use ./verify.sh oracle dev1 and ./verify.sh oracle unseen1 and ./verify.sh oracle blind1, then repeat with suffix 2. For each control name in the table use ./verify.sh NAME dev. The script stages tests outside the image, changes only the root seed for stress and blind runs and runs the actual tests/test.sh. Logs in final/ retain all raw values. report.py validates repeats, margins, resource limits and control failures. audit.py checks anonymous contents and writes the public manifest. The public contract specifies gene, donor, condition, block and token order, normalization, precision, aggregation, eligibility boundaries and ties. The full cohort is available, with no temporal or padding convention needed.

This is a synthetic targeted-panel benchmark. Performance on patient data and the difficulty for a particular frontier agent remain unmeasured.
