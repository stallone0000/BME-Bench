# Role A engineering report

## Scope and execution

The paper's reconstruction experiment is the fit gate. This task retains the actual latent-to-count computation. It does not attempt large-scale pretraining or evaluate the diffusion prior. See PROVENANCE.md for the source crosswalk. The spatial culture, assay artifacts, frozen program weights and six losses are benchmark designs. All genes are anonymous, all observations synthetic and no patient-level or clinical conclusions are supported.

Each suite covers 12 regimes of nine fields each. Each field has 9,216 cells and 96 gene queries. This gives 995,328 cell profiles per suite before permutation checks. The same lineage can span multiple response patches, a response can cross lineage boundaries, and acquisition drifts on another ordering. Regimes vary in coverage, missing panel, class balance, domain persistence, spike depth, gain variability and ambient similarity. These are inverse problems with unobserved labels and unknown capture efficiencies. Smoothing suppresses false switches but erases boundaries. Assigning more mass to active programs can inflate resting loss. Absorbing discrepancies into background can mask real lineage differences.

The frozen code path is panel.profiles → nnets.Decoder.forward → CrossAttentionBlock with gene queries → NegativeBinomialTransformerLayer.forward. This produces expression and dispersion on the full panel in both simulator and solver. The oracle estimates a joint distribution over the 15 decoder exemplars and an ambient grid. It uses the original count log mass at zero and the state-dependent count coefficient to batch likelihoods by depth. Three coupled bidirectional message passes trade local evidence across paths. It alternates prevalence and reset estimation with dispersion-weighted gain correction. No fitting of neural weights, downloaded checkpoints or GPU reservation is needed.

The verifier hashes the immutable decoder prefix and companion modules. The simulator imports only verified code. A spawned worker receives observations, executes the edited upstream method and returns only fixed-length numerical arrays. A call trace checks both frozen forward methods on every field. A standalone script has no dispatch path. This check establishes execution, not a proof of semantic dependence against malicious code. Schema, finiteness, simplex, range and two joint gene-column reversals are hard gates. The grader uses continuous losses, without timing or rounding in the objective.

## Measured verification

Executed with the authorized ARM64 base, CPU only, two CPUs, 3 GiB cgroup cap, swap disabled beyond that cap and networking off. The private scripts run and trial reproduce the build and verification commands. Run ./run build first, then ./trial oracle 1729 or ./trial oracle 744921. All four controls use the same trial wrapper and development seed. The default path runs tests/test.sh and reads the Harbor reward. The alternate path invokes the identical grader with its seed argument. Runtimes include container startup and the installation script. Peak is the cgroup memory.peak reading in bytes.

| Run | Seed | Reward | Seconds | Peak bytes | Digest of regime score array |
|---|---:|---:|---:|---:|---|
| dev1 | 1729 | 1.0 | 55.069 | 872751104 | b0c50e9c7bcc769e |
| dev2 | 1729 | 1.0 | 53.981 | 881369088 | b0c50e9c7bcc769e |
| stress1 | 744921 | 1.0 | 55.591 | 877490176 | 774d4c5872a4605e |
| stress2 | 744921 | 1.0 | 51.895 | 873209856 | 774d4c5872a4605e |
| holdout1 | 257188642 | 1.0 | 54.750 | 881627136 | 48d9a8e4606c3cad |
| holdout2 | 257188642 | 1.0 | 50.604 | 873586688 | 48d9a8e4606c3cad |

The 600 s verifier allowance is 10.8× the slowest oracle run. Repeats have identical full score arrays. Stress independently regenerates the track maps, cell states, fractions, depth draws, spike counts and molecule noise using the same instrument designs. Single-sample pilot runs exposed variance in the maxima. Seed 483017 gave 14.51% resting headroom. A provisional ceiling change still left sample-dependent lineage and boundary maxima at 12.62% and 11.09% on 861077. The final protocol aggregates three biological draws for each calibration, recalibrates the regime gates and leaves all pooled ceilings unchanged. Final development draws use 1729, 483017, 861077 and the independent draws use 744921, 1226209, 1604269. During nine-field calibration the probe with seed 6251043 passed twice, with reconstruction worst-case headroom at 14.16% and resting at 24.82%. We adjusted their limits to 51.8 and 0.0295, and tightened the lineage limit to 0.0307 after the spatial control failed multiple axes in only three regimes. The independently drawn stress suite passed with lineage worst-case headroom of 14.75%. We relaxed the lineage regime cap by 0.0001 to 0.0308 before the final repeated runs. That makes this one ceiling calibrated on the stress results. For an additional check after freezing every threshold, we fixed a separate holdout seed as the first seven hexadecimal digits of SHA-256 of seed_spec.json, interpreted as an integer. Run ./trial oracle 257188642 to repeat it. No new fitting of the solver was performed. The checks establish repeatability and new sample performance on these synthetic instruments. They do not establish transfer to a new real assay.

## Quantitative gates

Every loss is minimized. Headroom is 100 × (ceiling − observed) / ceiling. Worst denotes the maximum over the 12 regime means for each axis. Each regime has its own enforcement of the same ceiling.

| Metric | Gate | Ceiling | Dev | Dev margin | Stress | Stress margin | Holdout | Holdout margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lineage | pooled | 0.0218 | 0.017869524 | 18.03% | 0.018063075 | 17.14% | 0.018097445 | 16.98% |
| active | pooled | 0.0235 | 0.018922134 | 19.48% | 0.019213472 | 18.24% | 0.019015893 | 19.08% |
| resting | pooled | 0.0194 | 0.01588546 | 18.12% | 0.015794316 | 18.59% | 0.015327156 | 20.99% |
| ambient | pooled | 0.0935 | 0.077019583 | 17.63% | 0.076372631 | 18.32% | 0.076573814 | 18.10% |
| reconstruction | pooled | 35.1 | 28.768192 | 18.04% | 29.06944 | 17.18% | 28.792064 | 17.97% |
| boundary | pooled | 88.4 | 72.244258 | 18.28% | 72.961697 | 17.46% | 72.610391 | 17.86% |
| lineage | worst | 0.0308 | 0.025460993 | 17.33% | 0.026170678 | 15.03% | 0.025417549 | 17.48% |
| active | worst | 0.0311 | 0.025137907 | 19.17% | 0.025516151 | 17.95% | 0.025967803 | 16.50% |
| resting | worst | 0.0295 | 0.024284194 | 17.68% | 0.024105769 | 18.29% | 0.023603566 | 19.99% |
| ambient | worst | 0.112 | 0.092308192 | 17.58% | 0.093305092 | 16.69% | 0.092556624 | 17.36% |
| reconstruction | worst | 51.8 | 41.155286 | 20.55% | 42.032529 | 18.86% | 42.830299 | 17.32% |
| boundary | worst | 106 | 86.911943 | 18.01% | 87.288151 | 17.65% | 88.005967 | 16.98% |

The hard constraints pass on both suites. They have no continuous slack. Reward is binary, and the candidate must satisfy all 6 pooled and all 72 per-regime inequalities.

## Controls

The static model uses spike shrinkage, depth-aware count likelihoods and a fixed contaminant fraction. The stronger control uses all three paths, alternates joint negative-binomial posterior inference on nine contamination levels with robust efficiency estimation, and selects spatial bandwidth and pooling strength by leave-one-site-out predictive score across four widths and three powers. All code is in a-controls. Raw logs preserve exact floating-point values.

| Control | Reward | Failed pooled metrics | Regimes failing any | Regimes failing at least two |
|---|---:|---|---:|---:|
| nop | 0.0 | unimplemented method | n/a | n/a |
| standalone_bypass | 0.0 | separate predictor runs but leaves method untouched | n/a | n/a |
| decoupled_or_static | 0.0 | lineage, active, resting, ambient, reconstruction, boundary | 12 | 12 |
| strong_competent_baseline | 0.0 | lineage, active, reconstruction, boundary | 8 | 4 |

Strong control, losses by zero-based regime. Full precision determines failures.

| Regime | Lineage | Active | Resting | Ambient | Reconstruction | Boundary | Violations |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.03080551 | 0.03910752 | 0.01672043 | 0.08565043 | 43.71637 | 87.80713 | lineage, active |
| 1 | 0.01514737 | 0.0130041 | 0.01361017 | 0.08071257 | 26.73784 | 98.96653 | none |
| 2 | 0.02782907 | 0.03259119 | 0.01888045 | 0.08822975 | 46.72187 | 91.27764 | active |
| 3 | 0.01300894 | 0.0396365 | 0.01496431 | 0.07562114 | 33.8006 | 86.42354 | active |
| 4 | 0.02844932 | 0.01641805 | 0.007230558 | 0.09142713 | 30.09952 | 70.22006 | none |
| 5 | 0.03079742 | 0.044992 | 0.007957963 | 0.09905552 | 48.75958 | 95.05658 | active |
| 6 | 0.01869087 | 0.0243876 | 0.02863178 | 0.08069293 | 34.02736 | 93.87475 | none |
| 7 | 0.01900263 | 0.04329142 | 0.004565411 | 0.07470226 | 27.17796 | 69.43713 | active |
| 8 | 0.03300728 | 0.01772465 | 0.03148248 | 0.0876085 | 42.99491 | 90.92167 | lineage, resting |
| 9 | 0.03433436 | 0.03481111 | 0.01694698 | 0.08388914 | 50.19746 | 106.1477 | lineage, active, boundary |
| 10 | 0.03122998 | 0.03328022 | 0.02336539 | 0.0863809 | 52.54108 | 99.40133 | lineage, active, reconstruction |
| 11 | 0.01266541 | 0.02388404 | 0.007520875 | 0.09253645 | 22.07741 | 83.90917 | none |
| Pooled | 0.02458068 | 0.0302607 | 0.01598973 | 0.08554223 | 38.23766 | 89.4536 | lineage, active, reconstruction, boundary |

Regime 0 is a narrow second violation. Its lineage loss is 0.0308055054694079 against 0.0308. The control also fails four pooled axes, so that narrow violation does not drive the binary rejection. The controls show discrimination against these implementations. No live frontier-agent attempt was measured. The count in the status file uses the stricter two-or-more-axis criterion.
