# Role A engineering report

## Scope and execution

The benchmark reconstructs the missing nuclei of a spatially tagged section. Geometry and class composition come from the pinned cortex example. Gene residuals and proximity counts are simulated conditional on resampled and deformed coordinates. The coordinates of the query cells stay in the grader. There are no clinical subjects or treatment decisions in the grading loop.

A suite has 120 sections in 12 regimes with 10 independent draws per regime. These change landmark density, missing spatial strips, orientation, anisotropy, expression length scales, class and lane effects, panel width, capture efficiency and signal relative to background. Each suite covers 20,530 query nuclei. Conditional on the true geometry, each gene has two spatial covariance components plus shared class and batch effects and independent heteroscedastic residuals. Each additional capture measures all unordered query pairs with a distance-dependent Poisson count and nonspecific background. The early estimate cannot wait for either capture. Geometry at step five precedes the narrow capture. The final estimate must balance localization against neighbor identity and local edge lengths.

The CPU path uses the specified ARM64 compbio base, with no install, CUDA request or overlay. Stage 0 established that the small-section sampler runs without weights or proprietary components. The published atlas-scale training run is outside this task. Detailed source lineage, differences from the article and license handling are in PROVENANCE.md.

## Critical path

1. The engine checks the starter and immutable file hashes. The verifier imports the fixed source into a fresh temporary package and starts a separate unprivileged Python process for the two submitted modules. Only observed fields are sent to the worker. The return channel accepts fixed-size coordinate buffers. Tests and the solution stay outside the public image.
2. The engine executes the upstream masked mean, the discrete cosine schedule, the sampling loop, the step wrapper and the reverse mean using the upstream prefactor functions. Each section produces eight clean outputs and eight state transitions. The sampler restores the fixed anchor frame. The last transition determines three of five scores. Solely writing a separate predictor never enters this path.
3. The reference installs implementations into the existing model and self-attention files. At the initial step the upstream position and time fusion path supplies the molecular channels to a spatial encoder. The reference evaluates a conditional Gaussian field at quadrature nodes, factoring out shared spatial terms and tag-specific nuisance terms. It uses a joint likelihood across the section, including correlations between query nuclei. Acquisition of the broad capture updates ambiguous modes before local optimization. Both captures subsequently contribute count likelihoods, including zero counts. The solver uses analytic gradients through the joint covariance, a state-dependent penalty and deterministic limited-memory quasi-Newton updates. The learned attention backbone is replaced by this numerical conditioning mechanism. There is no stochastic optimization or hidden training cache.
4. The grader computes five errors independently of the submission. Hard gates reject unmodified interfaces, changed fixed source, incorrect shapes, nonfinite values and out-of-bounds clean or final coordinates. There are no landmark rows in the output, so landmark motion is impossible. Activation times are enforced by the harness. No soft allowance applies to these discrete constraints. Verified with identity, translated, tied-neighbor and reverse-operator checks in check.py and the single format smoke test.

## Baseline development and validation protocol

The initial higher-landmark pilot left the strong control too close. The final design tests sparser retention and partially disjoint processing lanes. This makes the correlation between query cells important even before capture. The control uses the same calibrated anchor-conditioned Gaussian field and spatial integration as the reference, then retains per-cell posterior means and full 2D covariances. It runs a staged joint optimization of the calibrated Poisson likelihood with those priors, assimilating broad and narrow capture and using analytic gradients and annealed weights. It lacks the joint molecular likelihood between query cells. The static control uses the anchor-conditioned posterior without capture refinement. The independent predictor is a standalone radial kernel ridge regressor. Neither it nor the untouched starter changes the required modules.

Six-section pilot suites were noisy in their most difficult regimes. With the reference frozen, we extended each regime to ten sections, keeping every pilot section, and calibrated worst-case guardrails over those expanded suites. All pooled thresholds were fixed before the independent runs. The two validation seeds informed the number of sections and the guardrails. The third validation seed (first eight hex digits of the pinned commit) passed but left only 13.50% on worst-regime molecular error. The release raises this one per-regime ceiling from 0.0545 to 0.056. The blind seed uses the next eight digits. No section selection or oracle refitting was used. The final headroom tables include every regime maximum. The release runs of the development suite, blind suite and controls are in evidence/release. The three validation suites in evidence/final ran twice with the stricter molecular ceiling. The tables apply the release ceilings to the full-precision values in those logs. All validation runs passed both sets of ceilings. Reproduce with build.sh followed by run.sh oracle or run.sh CONTROL_NAME. For a separate seed use run.sh oracle SEED. The default executes tests/test.sh. Alternate runs call the same grade function with an explicit seed. Manual runs used --rm, two CPUs, four thread caps of two, no network and a 3 GiB cgroup including the verifier. No VRAM was requested or used. Reward depends on the error gates and validity, with a generous process timeout. No runtime ranking is used.

The blind check here measures generalization across random draws of these phantoms, not new specimens or assays. The oracle and all thresholds remained fixed for the release blind run. The five pooled margins and four of the five worst-regime margins fall in the target band on that seed. The exception is the molecular per-regime ceiling, with 33.14% margin on the blind run. Its pooled margin there is 22.34%. The same guard has only 15.82% margin on validation 3. No single ceiling can put both maxima inside 15–24% (0.047143 / 0.85 exceeds 0.037443 / 0.76). Tightening it to the blind draw would sacrifice fairness on the harder draw. This variability is isolated to the early molecular guard. The remaining four axes satisfy the band at both levels across every suite.

## Measured oracle performance

All values are errors. Margin is 100 × (ceiling − error) / ceiling. The worst row for each metric is the largest of its twelve regime means. The separate suites reuse the measurement laws and source tissue, with new draws of cell subsets, deformations, tags, molecular fields and captures.

| Lock | Metric | Ceiling | Dev | Margin | Validation 1 | Margin | Validation 2 | Margin | Validation 3 | Margin | Blind | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| POOLED | Molecular | 0.032 | 0.02621731 | 18.07% | 0.02598860 | 18.79% | 0.02623099 | 18.03% | 0.02556273 | 20.12% | 0.02484966 | 22.34% |
| POOLED | Broad geometry | 0.011 | 0.00894758 | 18.66% | 0.00889174 | 19.17% | 0.00875952 | 20.37% | 0.00878652 | 20.12% | 0.00876149 | 20.35% |
| POOLED | Localization | 0.0142 | 0.01153781 | 18.75% | 0.01143109 | 19.50% | 0.01136067 | 20.00% | 0.01135531 | 20.03% | 0.01145356 | 19.34% |
| POOLED | Contact loss | 0.137 | 0.11248164 | 17.90% | 0.11149857 | 18.61% | 0.11042122 | 19.40% | 0.11076769 | 19.15% | 0.11253166 | 17.86% |
| POOLED | Local length | 0.0108 | 0.00886012 | 17.96% | 0.00885001 | 18.06% | 0.00870239 | 19.42% | 0.00878489 | 18.66% | 0.00878593 | 18.65% |
| WORST | Molecular | 0.056 | 0.04398173 | 21.46% | 0.04574698 | 18.31% | 0.04322840 | 22.81% | 0.04714283 | 15.82% | 0.03744275 | 33.14% |
| WORST | Broad geometry | 0.0131 | 0.01061358 | 18.98% | 0.01048580 | 19.96% | 0.01099776 | 16.05% | 0.01087467 | 16.99% | 0.01019468 | 22.18% |
| WORST | Localization | 0.01625 | 0.01321691 | 18.67% | 0.01258248 | 22.57% | 0.01336354 | 17.76% | 0.01344857 | 17.24% | 0.01294073 | 20.36% |
| WORST | Contact loss | 0.153 | 0.12329545 | 19.41% | 0.12426948 | 18.78% | 0.12100291 | 20.91% | 0.12383721 | 19.06% | 0.12471751 | 18.49% |
| WORST | Local length | 0.0127 | 0.01046218 | 17.62% | 0.01002179 | 21.09% | 0.01008953 | 20.55% | 0.01040460 | 18.07% | 0.00987838 | 22.22% |

| Suite and seed | Rewards | Seconds | Peak cgroup MiB | Minimum 600 s factor | Repeat |
|---|---|---|---|---:|---|
| dev 826143 | 1.0 / 1.0 | 71.878 / 53.651 | 645.2 / 645.9 | 8.35× | identical at 17 digits |
| unseen 39157817 | 1.0 / 1.0 | 82.395 / 81.996 | 644.2 / 644.1 | 7.28× | identical at 17 digits |
| holdout 17021951 | 1.0 / 1.0 | 86.432 / 82.831 | 646.1 / 646.9 | 6.94× | identical at 17 digits |
| fresh 1693519541 | 1.0 / 1.0 | 78.190 / 78.558 | 644.5 / 643.6 | 7.64× | identical at 17 digits |
| blind 1514986630 | 1.0 / 1.0 | 73.153 / 51.193 | 647.9 / 647.3 | 8.20× | identical at 17 digits |

## Controls

| Control | Reward | Molecular | Broad | Location | Contacts | Length | Regimes failing ≥2 ceilings |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | entry gate | — | — | — | — | n/a |
| standalone_bypass | 0.0 | entry gate | — | — | — | — | n/a |
| decoupled_or_static | 0.0 | 0.046229024 | 0.028007014 | 0.046217409 | 0.404816313 | 0.037424725 | 12 |
| strong_competent_baseline | 0.0 | 0.046229024 | 0.014842825 | 0.016792242 | 0.144349542 | 0.013219115 | 7 |

The strongest control violates the following individual regime ceilings. The final column lists only per-regime failures. Pooled constraints are evaluated separately.

| Regime | Molecular | Broad | Location | Contacts | Length | Violations |
|---|---:|---:|---:|---:|---:|---|
| laminar | 0.041949575 | 0.016551263 | 0.019514007 | 0.160570988 | 0.014887796 | Broad geometry, Localization, Contact loss, Local length |
| seam | 0.040078867 | 0.014182049 | 0.016053918 | 0.138474026 | 0.012213210 | Broad geometry |
| oblique | 0.045469559 | 0.014444385 | 0.016774463 | 0.144155844 | 0.012660087 | Broad geometry, Localization |
| thin_panel | 0.053243612 | 0.017049435 | 0.019544579 | 0.139825581 | 0.015769191 | Broad geometry, Localization, Local length |
| low_capture | 0.026522109 | 0.013486604 | 0.018075565 | 0.179025424 | 0.014309680 | Broad geometry, Localization, Contact loss, Local length |
| deep_void | 0.046996044 | 0.012659720 | 0.014616362 | 0.127486188 | 0.011157853 | none |
| strong_markers | 0.051293054 | 0.015106361 | 0.016155555 | 0.143973214 | 0.012228123 | Broad geometry |
| lane_shift | 0.057800305 | 0.015852439 | 0.016891784 | 0.139834337 | 0.013011560 | Molecular, Broad geometry, Localization, Local length |
| fine_domains | 0.034411369 | 0.012528538 | 0.014348565 | 0.138701923 | 0.011424049 | none |
| dilution | 0.038718405 | 0.012682326 | 0.013842992 | 0.130608108 | 0.010819503 | none |
| sparse | 0.051337588 | 0.015137295 | 0.017212369 | 0.145685279 | 0.013161008 | Broad geometry, Localization, Local length |
| compound | 0.066927804 | 0.018433488 | 0.018476742 | 0.143853591 | 0.016987322 | Molecular, Broad geometry, Localization, Local length |
