# Role A verification report

## Scope and integration

A repeated-target EEG decoder must associate lost markers, estimate the aligned neural coordinates under that uncertainty, and reconstruct contrast fields at four levels. The benchmark adapts the paper’s conditional decoder to calibrated visual stimuli. It does not require human data or claim natural-image or clinical performance. See PROVENANCE.md for citations, source ranges and differences from training at publication scale.

Harbor 0.28.0 loaded the task through its Task model and confirmed the timeouts, CPUs and GPU count. Execution was verified directly with Docker. The ARM64 neuro-signal image supplies Python 3, NumPy, SciPy and PyTorch. CPU-only inference fits the stated limits. The GPU flag from the seed was waived using the CPU option in the specification. No network, external model weights, package changes or additional services were used. The dev build used the exact prescribed tag. The runtime command in gate.sh uses Docker --rm, network isolation, two CPUs, no GPU and a 2900 MiB memory and swap limit.

The phantom uses posterior-to-anterior spatial fields and biphasic early and late potentials. Six overlapping stimuli share each of six epochs. Twelve equipment profiles vary interval, autoregressive background, spatial covariance, gain, ocular and line interference, alpha activity, marker persistence, electrode outages and target scatter. Each suite contains 3,840 independent target groups and 23,040 multichannel EEG epochs. Dev seed 631199 and independent seed 88623571 share equipment profiles. The latter redraws nuisance fields, transitions, labels, targets, distractors and noise. Thresholds were fixed before running it.

The reference whitens observed leads with the stationary boundary correction, integrates nuisance modes and distractors, and constructs likelihood ratios for the shared neural condition. It integrates all 46,656 event histories with joint Gaussian precision and determinant terms. Marginals and conditional first moments drive the upstream neural projection, cached attention blocks, logit head and cumulative residual quantizer. Eight-dimensional coordinates and a 17-entry scalar codebook allow a small pretrained instrument to exercise the full prediction loop. No test-time learning occurs.

The verifier stages only the allowed files, checks hashes of frozen code and calibration, and runs submission callbacks in a separate process. The main container stays root. The verifier independently checks every returned level via upstream masked forward and cumulative embedding synthesis. A detached prediction script cannot supply either required method. Each group has six condition-specific trajectories. The public smoke is uncalibrated and checks interface behavior only.

A private direct sensor-covariance calculation in a-controls/crosscheck.py independently checks the reduced model. Maximum absolute differences were 5.52e−13 for slot marginals and 1.26e−13 for conditional means or less. In a clean calibration check on 96 patterns, contrast RMSE declined through 0.4849, 0.3816, 0.1345 and 0.0260. Permuting the stimulus association raised the final error to 0.8329. See crosscheck.log.

## Oracle margins

For each lower-is-better error the margin is 100 × (cap − observed) / cap. Worst denotes the largest value over the twelve regimes on that axis. Both repeated runs gave identical printed values at full precision in every cell.

|Lock|Axis|Cap|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
|pool|Neural|0.660|0.5400858|18.17%|0.5387063|18.38%|
|pool|Brier|0.385|0.3138453|18.48%|0.3141760|18.40%|
|pool|Log|0.755|0.6107947|19.10%|0.6091443|19.32%|
|pool|Contrast|0.416|0.3393200|18.43%|0.3358509|19.27%|
|pool|Localized|0.480|0.3927346|18.18%|0.3932999|18.06%|
|pool|False|0.187|0.1527102|18.34%|0.1524659|18.47%|
|max|Neural|0.705|0.5712716|18.97%|0.5691050|19.28%|
|max|Brier|0.459|0.3572454|22.17%|0.3618173|21.17%|
|max|Log|0.893|0.6880909|22.95%|0.7217826|19.17%|
|max|Contrast|0.438|0.3559978|18.72%|0.3476719|20.62%|
|max|Localized|0.509|0.4134447|18.77%|0.4121851|19.02%|
|max|False|0.204|0.1651441|19.05%|0.1701875|16.57%|

All four oracle trials passed all discrete gates. Each trial includes 12/12 valid regimes, 23,040 rendered conditions and 92,160 full-resolution level maps. Schema, finite values, bounds, simplex, frozen-source checks, runtime call checks and masked consistency are hard pass/fail requirements. There is no percentage slack on discrete checks.

|Run|Reward|Verifier seconds|600 s / elapsed|Peak GiB|
|---|---:|---:|---:|---:|
|reference1|1.0|87.360|6.87×|1.295|
|reference2|1.0|84.887|7.07×|1.292|
|fresh1|1.0|90.354|6.64×|1.288|
|fresh2|1.0|90.908|6.60×|1.289|
|nop|0.0|5.711|105.06×|0.912|
|standalone_bypass|0.0|7.808|76.84×|0.911|
|decoupled_or_static|0.0|38.673|15.51×|1.128|
|strong_competent_baseline|0.0|45.809|13.10×|1.146|

Timing brackets tests/test.sh and includes interpreter startup. Peak is the container cgroup memory.peak in bytes converted to GiB. Raw per-run records are in runs/.

## Discrimination

The untouched workspace and the independent median matched-filter predictor both leave the mandatory hooks unimplemented. The static control uses the full noise model and frozen renderer, propagating prior slot probabilities without EEG-driven association. The strong control uses the same calibrated Gaussian factors as the reference, 37 initializations per group, 24 structured variational updates with chain forward-backward and full latent covariance, evidence-bound selection and run-zero conditional refits. Both numerical controls have the complete reference renderer. Their failures are quantitative.

|Control|Reward|Neural|Brier|Log|Contrast|Localized|False|Failed pooled axes|Regimes over ≥2 limits|
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
|nop|0.0|—|—|—|—|—|—|entry point|—|
|standalone_bypass|0.0|—|—|—|—|—|—|entry point|—|
|decoupled_or_static|0.0|0.8904411|0.8288865|1.7781442|0.5100449|0.5679152|0.0742543|Neural, Brier, Log, Contrast, Localized|12|
|strong_competent_baseline|0.0|0.5829080|0.4008354|1.2367588|0.3721578|0.4270110|0.2249213|Brier, Log, False|12|

### Strong control by regime

|Index|Neural|Brier|Log|Contrast|Localized|False|Misses|
|---|---:|---:|---:|---:|---:|---:|---|
|0|0.567437|0.409235|1.201417|0.359202|0.416968|0.231164|Log, False|
|1|0.610820|0.392430|1.248669|0.387844|0.418701|0.219771|Log, False|
|2|0.575540|0.451008|1.324554|0.370534|0.450204|0.239592|Log, False|
|3|0.551726|0.346130|1.017579|0.357634|0.404532|0.204236|Log, False|
|4|0.558608|0.369318|1.148787|0.357150|0.427798|0.217042|Log, False|
|5|0.573181|0.373916|1.136444|0.367730|0.411845|0.216519|Log, False|
|6|0.583588|0.365120|1.129376|0.378461|0.430183|0.213578|Log, False|
|7|0.626340|0.468418|1.444524|0.398338|0.441807|0.243652|Brier, Log, False|
|8|0.621595|0.449268|1.385498|0.393821|0.448294|0.242345|Log, False|
|9|0.598912|0.372437|1.238985|0.377731|0.433716|0.218267|Log, False|
|10|0.546404|0.389642|1.218732|0.350992|0.411355|0.218554|Log, False|
|11|0.580745|0.423102|1.346541|0.366457|0.428727|0.234336|Log, False|

No frontier agent trial was performed. The wrong controls establish numerical discrimination against these implementations. Independent review remains with Role B.

## Contract audit

Checked run order, zero-indexed onset and termination, finite support and simultaneous overlap, stationary prehistory, missing-lead semantics, amplitude units, target scatter, matrix orientation, full-epoch availability, slot conditioning, flattening order, position of the neural start, within-level visibility, interpolation edges, cumulative versus clipped fields, floating tolerances and order of averaging. Slot probabilities and continuous token expectations require no tie resolution. Public hashes and anonymity findings are in PUBLIC-HANDOFF.md.
