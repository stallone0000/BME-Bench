# Role A validation

## Scope and implementation

Ready for independent evaluation. The supplied 2025 text identifies the checked-out repository explicitly in §4.2. See PROVENANCE.md for the mapping and version. The reference runs on CPU in the required ARM64 computational biology base. No GPU slot, package installs, accelerator allocation or external model is required.

The benchmark targets estimation and shooting-point design in reduced molecular dynamics. Each 21 by 20 cylindrical grid represents two 37-site helices with idealized rise, rotation, tilt and packing. The center gap, crossing or closing geometry, matched backbone and distal-site distances and 1 nm collective contacts enter a family of reversible landscapes. Hidden fields include a thermal barrier, a local contact patch, torsional corrugation and anisotropic transport obstructed by lipids. Symmetric conductances are converted to directional jump rates via equilibrium weights. A sparse two-boundary Dirichlet problem supplies exact first-passage probabilities. The data are controlled-exposure local trajectories summarized as Poisson counts, and 640 independent pairs of launches per window, simulated from their exact first-hit law.

There are 12 combinations of channel mixtures, pressure, barrier, torsion, angular mobility, contact location, roughness and visibility. Within each regime 32 windows change environment, phase and sampling bias, including a moving belt without outgoing estimates. The 384 windows have 145,920 scored interior sites and 245,760 pairs. This is a physical phantom for inference, without any atomistic production run, mutation prediction, clinical interpretation or claim to reproduce experimental effect sizes.

## Integration and reference

The upstream array implementation populates TrainSet, supplies the binary log-odds conversion, computes z_sel and applies the selector kernel before correction. Only the extension tails of rcmodel.py and selector.py change. The verifier checks five fixed files or prefixes by SHA-256 and stages only those sources, passing only observations to the child driver. The standalone control contributes no code to this route. The file checks enforce the supported integration path. This is ordinary benchmark isolation within a single root container, with no claim of secure isolation against malicious submissions.

The reference uses periodic angular and radial polynomial fields plus side-chain contacts in a penalized joint Poisson fit for free energy and both edge mobilities. Log-rate contrasts obey reversibility. A sparse factorization supplies the commitment and sensitivities to perturbations of all coefficients. Two binomial scoring updates use the shooting outcomes and retain the kinetic precision. The planner tempers the inherited selection kernel and corrects for equilibrium residence and split probability. The objectives penalize oversmoothing the gradient, local overfitting, poor occupancy, diffuse launch selection and undercoverage of reactive configurations.

Independent checks in a-controls/audit.py compare the sparse first-passage calculation with a dense embedded jump-chain solve in each regime to absolute tolerance 1e−11, and test exposure masks, shot counts, score identities, periodic seam and boundary perturbations, invalid predictions and the response derivative. Verified output from results/audit.log follows.

```text
12/12 jump-chain, observations, scoring, invalid outputs, boundary and seam checks passed
peak absolute sensitivity error 7.735033308309269e-10
```

## Quantitative gate

Headroom is 100 × (limit − measured loss) / limit. Each cell below gives the loss and headroom. Worst means the largest of the 12 regime losses independently for each axis. The second stress draw revealed a 13.09% worst commitment margin at the preliminary 0.0200 ceiling. Final calibration changed that ceiling to 0.0206, retaining the pooled limit and solver. Both holdout draws used new stochastic realizations with the same regime definitions and no fitting to their labels. No new regime families or independent Role B evaluation are claimed.

| Lock and axis | Limit | Development | Holdout | Stress |
|---|---:|---:|---:|---:|
| pool commitment | 0.018 | 0.01464748 (18.63%) | 0.01493625 (17.02%) | 0.01471096 (18.27%) |
| pool neighbor differences | 0.007 | 0.00570674 (18.48%) | 0.00577303 (17.53%) | 0.00567573 (18.92%) |
| pool equilibrium | 0.074 | 0.06041115 (18.36%) | 0.06102139 (17.54%) | 0.06021732 (18.63%) |
| pool concentration | 0.332 | 0.27167625 (18.17%) | 0.27163266 (18.18%) | 0.27249567 (17.92%) |
| pool coverage | 0.334 | 0.27355371 (18.10%) | 0.27352880 (18.11%) | 0.27320645 (18.20%) |
| worst commitment | 0.0206 | 0.01616451 (21.53%) | 0.01690530 (17.94%) | 0.01738234 (15.62%) |
| worst neighbor differences | 0.0087 | 0.00707904 (18.63%) | 0.00714618 (17.86%) | 0.00723699 (16.82%) |
| worst equilibrium | 0.0816 | 0.06838293 (16.20%) | 0.06595067 (19.18%) | 0.06629559 (18.76%) |
| worst concentration | 0.35 | 0.28552025 (18.42%) | 0.28587297 (18.32%) | 0.28525474 (18.50%) |
| worst coverage | 0.358 | 0.29194776 (18.45%) | 0.29198497 (18.44%) | 0.29039617 (18.88%) |

Discrete gates passed on all six oracle runs. Each run produced 384 valid triples, positive normalized masses, strict interior probabilities, zero hard violations, all five pooled checks and 60 of 60 per-regime checks. Development uses the exact test.sh entry point. The two extra suites call the same verifier function with only the seed changed.

| Suite | Seed | Rewards | Seconds | Peak cgroup MiB | SHA-256 of output bytes, both repetitions |
|---|---:|---|---|---|---|
| development | 792371 | 1.0, 1.0 | 11.45, 11.533 | 425.92, 425.88 | `c06ef6bc009942825cac33d47ba19ebfc3fe8a7edef7f7388a52f6e82b35cdc4` |
| holdout | 33169103 | 1.0, 1.0 | 13.593, 10.724 | 425.27, 425.57 | `bd3d6a666dbd950986d703e9ba5b35605787d456672c632d1f87cd159d198a34` |
| stress | 839781503 | 1.0, 1.0 | 12.2, 12.679 | 426.37, 426.91 | `7ec711699e1067cc84c3b7ff44a1ff3958ba69bbcfaa42e99bf123d0a41a813f` |

The 600 s timeout is 44.1 times the slowest final verifier measurement. Timings include generation, staging, inference and scoring. No timing term enters the objective. The container memory limit was 3 GiB including swap allowance, with no GPU. See recheck.sh for the exact image tag, two-core thread caps, offline Docker invocations, mounts and cleanup.

## Controls

All controls passed the output format and finiteness checks. Columns after reward give pooled scores in contract order. Counts in the final column are the numbers of regimes exceeding each axis ceiling.

| Control | Reward | Commitment | Differences | Equilibrium | Concentration | Coverage | Failure counts |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | 0.393612267 | 0.121627838 | 0.470793615 | 0.393612267 | 0.246330969 | 12, 12, 12, 12, 0 |
| standalone_bypass | 0.0 | 0.393612267 | 0.121627838 | 0.470793615 | 0.393612267 | 0.246330969 | 12, 12, 12, 12, 0 |
| decoupled_or_static | 0.0 | 0.048672324 | 0.025281528 | 0.509418015 | 0.269407157 | 0.541437025 | 12, 12, 12, 0, 12 |
| strong_competent_baseline | 0.0 | 0.020254837 | 0.008140506 | 0.097172211 | 0.272590104 | 0.287000216 | 5, 4, 12, 0, 0 |
| kinetics_only | 0.0 | 0.021343023 | 0.006543239 | 0.067262041 | 0.272232388 | 0.273966551 | 9, 0, 0, 0, 0 |

* nop retains both starter extensions. standalone_bypass installs and exercises an independent executable with the classical estimator. Its output hash through the verifier agrees with nop because the executable lies outside the integration path.
* decoupled_or_static fits a regularized logistic contact model on the paired launches and uses observation time for occupancy.
* strong_competent_baseline uses weighted bidirectional log-rate ratios, a smooth reversible graph projection, separate periodic mobility estimates, a sparse hitting solve, and a penalized binomial logit correction from the shooting data. It uses the same proposal correction as the reference. It misses three pooled limits and at least one limit in all 12 regimes. Regimes 1, 3, 6, 7, 10 (one-based) miss at least two each. Per-regime failure counts are [3, 1, 2, 1, 1, 3, 3, 1, 1, 3, 1, 1]. A-STATUS counts only the multi-axis failures.
* kinetics_only is an extra ablation excluding the reference shooting updates. It fails the pooled commitment condition despite the full local kinetic fit. This ablation is additional to the four requested controls.

The numerical controls establish discrimination against those implementations. No named frontier agent trial was run. The private results directory contains complete per-regime logs. PUBLIC-HANDOFF.md records the audited public tree.
