# Role A verification

## Scope and implementation

The seed assigns T06_CPS to a neuro-oncology inverse problem. The physics task reproduces a single-scan inference setting and its normalized-time grid forecasts. There are no clinical recommendations, private scans or claims of reproducing patient outcomes. The upstream neural training experiment exceeds the runtime budget. CPU inference uses the paper's finite-difference prediction path. See PROVENANCE.md for the source audit.

The workspace preserves the 3D product-rule residual, Gaussian initial condition and the segmentation and metabolic data terms from the official code with a NumPy backend. The solver extends PDE and Losses in place. For each face, the unit-increment Laplacian contributes the center coefficient and the gradient correction adds the difference between face and center coefficients. Their sum gives the conservative face conductance. PDE.pde3d generates all six coefficients for the compiled stepping loop. PDE.ic supplies every initial field. The two original segmentation losses select a starting scale among nine tissue-specific evolutions. The joint fit then uses the original smooth visibility function alongside a new censored scanner residual. It infers 17 quantities including source, integrated kinetics, cutoffs, translation, spatial gain, offset and nonlinear uptake suppression. The reference uses scaled damped Gauss–Newton with a block Jacobian. All seeds belong to the generator.

The worker receives only shuffled measured volumes and metadata. Prefix hashes, per-subject method observation and separate float64 sparse replay protect the integration path. Call monitoring checks invocations, not semantic data flow against a malicious submission. Review any suspicious no-op calls. A separate process computes scores from the replay. Frozen code and all four methods are required. For each submitted vector the verifier checks the full 13,005 density values. Shared flux cancels between adjacent cells, no edge crosses the box, and the maximum outgoing diffusion plus growth bound is (6×19/6.25 + 14)/40 < 1.

## Experiments

Each seed generates 12 groups of 24 stratified phantoms. The groups cover mild blur, enlarged cavities, strong central voids, resolution loss with displacement, high-contrast tissue with missing planes, large brains with severe voids, strong motion across tracts, ventricular expansion with dropout, small brains with broad blur, high gain gradient under motion, deep suppression with gain variation and a combined severe regime. Tissue morphology, growth, motion direction, cutoffs, calibration and correlated fields are redrawn. The 1% endpoint measures synthetic extent only.

The pooled limits were fixed using development seed 313 before evaluating independently generated seed 41369021. The latter changes all subject draws under the same regime families. Both passed on first comparison. Two secondary group ceilings were tightened after that comparison, early density from 0.0289 to 0.02755 and infiltration from 0.0057 to 0.00565. No solver or pooled limits changed. The private stress launcher changes only the seed and file locations. Final runs below use fresh containers from the final image. Exact inputs, outputs and comparisons can be regenerated with run and check in this directory after rebuilding the image. Commands use Docker with network disabled, 2 CPU quota, 3 GiB cgroup cap, no GPU and the four requested thread limits.

| Run | Reward | Seconds | 600 s factor | Peak MiB | Max replay deviation | Prediction SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| dev1 | 1.0 | 26.736 | 22.4× | 322.8 | 4.440892098500626e-16 | c0c509b06c54c75bd048373c8f6c18aacf283a5d8b88afbd4ccbbd2a19475c17 |
| dev2 | 1.0 | 41.679 | 14.4× | 323.4 | 4.440892098500626e-16 | c0c509b06c54c75bd048373c8f6c18aacf283a5d8b88afbd4ccbbd2a19475c17 |
| hold1 | 1.0 | 27.358 | 21.9× | 323.5 | 6.661338147750939e-16 | 8ae85b82c43f738685040ca915eb67cba6bccab30c7cd407eff1c73536a980c8 |
| hold2 | 1.0 | 40.809 | 14.7× | 323.7 | 6.661338147750939e-16 | 8ae85b82c43f738685040ca915eb67cba6bccab30c7cd407eff1c73536a980c8 |

Timing includes generation, worker compilation, calibration, transport, replay and grading. Peak comes from memory.peak for the container. The four discrete gates (module integration, parameter validity, physical density bounds, replay) passed on every subject in every oracle run. There is no time-based quality component. logs/audit checks the smoke interface, true mask supports, nonzero early norms and zero errors at truth.

## Dual lock

Headroom is 100 × (1 − error/ceiling). For the group lock, the binding margin is the smallest of the five worst-group margins in that suite. Each component is also reported separately.

| Comparison | Cap | Dev | Margin | Holdout | Margin |
|---|---:|---:|---:|---:|---:|
| Pooled Spread balance | 0.0423 | 0.035296621 | 16.56% | 0.032786891 | 22.49% |
| Pooled Origin (mm) | 0.096 | 0.077832633 | 18.92% | 0.080667581 | 15.97% |
| Pooled Early density | 0.021 | 0.017291381 | 17.66% | 0.016718385 | 20.39% |
| Pooled Visibility | 0.01 | 0.008125586 | 18.74% | 0.008152116 | 18.48% |
| Pooled Infiltration | 0.00405 | 0.003335753 | 17.64% | 0.003089026 | 23.73% |
| Worst Spread balance | 0.061 | 0.050983889 | 16.42% | 0.048478538 | 20.53% |
| Worst Origin (mm) | 0.144 | 0.119406477 | 17.08% | 0.122332118 | 15.05% |
| Worst Early density | 0.02755 | 0.023366122 | 15.19% | 0.020791906 | 24.53% |
| Worst Visibility | 0.0118 | 0.009454723 | 19.88% | 0.009887363 | 16.21% |
| Worst Infiltration | 0.00565 | 0.004753017 | 15.88% | 0.004298278 | 23.92% |

## Controls

All four controls live under a-controls. The standalone implementation runs a working copy in a separate directory and leaves the actual entry points untouched. The static control fits the source centroid and selects among nine complete 3D simulations using both segmentation losses with fixed visibility and no joint scanner correction. The strong control has the full conservative evolution and jointly estimates 16 unknowns. It adds two starts and a pseudo-Huber tracer objective, models affine gain, censoring, background, blur, translation and central depletion with a common fourth-power fractional attenuation. It can fit the attenuation strength per patient. Subject variation in attenuation shape confounds the spread estimate.

| Control | Reward | Five pooled losses in contract order | Groups exceeding ≥2 limits | Peak MiB |
|---|---:|---|---:|---:|
| nop | 0.0 | Starter infer unresolved | n/a | 210.3 |
| standalone_bypass | 0.0 | Starter infer unresolved | n/a | 211.5 |
| decoupled_or_static | 0.0 | 0.327006547, 1.482234341, 0.195730841, 0.069389534, 0.049395230 | 12 | 319.6 |
| strong_competent_baseline | 0.0 | 0.087768510, 0.110021273, 0.045023477, 0.010295826, 0.005597856 | 9 | 322.8 |

| Strong control group | Spread | Origin | Early | Visibility | Extent | Misses |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.01584869 | 0.05429018 | 0.00975405 | 0.00683211 | 0.00281941 | 0 |
| 2 | 0.07127002 | 0.07995197 | 0.03194899 | 0.00919239 | 0.00391123 | 2 |
| 3 | 0.14262345 | 0.15793149 | 0.07666731 | 0.01357159 | 0.00772405 | 5 |
| 4 | 0.04136479 | 0.08504528 | 0.01947352 | 0.00913174 | 0.00365623 | 0 |
| 5 | 0.08193908 | 0.12027169 | 0.04337627 | 0.00975481 | 0.00599819 | 3 |
| 6 | 0.10393024 | 0.07669906 | 0.06431017 | 0.00908412 | 0.00437371 | 2 |
| 7 | 0.08170078 | 0.10593497 | 0.04034990 | 0.00941151 | 0.00521662 | 2 |
| 8 | 0.10278940 | 0.12115569 | 0.04652127 | 0.01263075 | 0.00556999 | 3 |
| 9 | 0.10828930 | 0.19842237 | 0.05911733 | 0.01256469 | 0.00843244 | 5 |
| 10 | 0.04550117 | 0.06231528 | 0.02732356 | 0.00927662 | 0.00467951 | 0 |
| 11 | 0.12020775 | 0.11682857 | 0.05649480 | 0.01170358 | 0.00554710 | 2 |
| 12 | 0.13775746 | 0.14140872 | 0.06494455 | 0.01039601 | 0.00924577 | 3 |

Raw final logs under logs/ retain all group values and process results. This measures the named controls only. Blind frontier-agent performance remains untested.
