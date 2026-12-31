# Round 0 engineering report

## Decision and scope

Ready for independent review. This is an offline cardiac short-axis cine reconstruction benchmark on the specified ARM64 imaging base. The published training pipeline requires restricted data and unavailable trained weights. The task retains adjacent-image conditioning, multistep latent noise prediction, decoding and two rounds of recursive interpolation with a small frozen phantom model. The seed requests GPU availability. CPU execution met both limits so the task reserves zero GPUs. No external data, downloads, clinical checkpoints or verifier-time fitting are involved.

## Execution and grounding

The private provenance map identifies exact sections, source locations and changes. Each exam has two full complex Cartesian segmented acquisitions of five synchronized short-axis planes. Rows within each four-line group have different shot IDs. Independent phase ramps vary through the heartbeat, and complex noise and impulsive interference obscure the clean anchors. Each missing plane must be estimated from surrounding recovered or generated planes. The output has 17 × 8 × 64 × 64 real-valued voxels. Ground truth is a separately rendered dense biventricular phantom with moving cavities, variable wall, partial volume, papillary structures, inhomogeneity, contraction and rotation. No ground truth, labels or motion fields enter inference.

The 12 zero-based profiles in tests/phantom.py cover moderate motion, large offset, low contrast-to-noise with weak contraction, thick wall, thin wall with dilation, fast contraction with phase distortion, enlarged right cavity with RF interference, strong torsion, high noise with drift, asymmetric enlargement with curvature, thick wall with vigorous contraction, and combined drift, torsion and interference. Two independent size and contrast strata per profile yield 24 exams per run. A regime score averages its two exams. The second lock is the maximum of these 12 regime scores. Six pooled and six maximum comparisons must all pass.

The solver edits Volume.recover and CineInterpolator.forward. The grader normalizes away just these two method bodies, checks the remaining engine and filter hashes, runs student methods in a separate worker and passes only dense numeric buffers back to the trusted engine. The parent runs the adapted upstream Volume.upsample, paired preparation, schedule construction, deterministic reverse iterations, decoding and interleaving. The worker cannot supply final missing images to the grader. Each exam generates 32 then 64 midpoints, with four reverse iterations per batch. That is 9,216 conditional image evaluations per suite. Level 1 depends on the actual decoded level 0 images. The bypass control supplies an independent cubic reconstruction entry point and fails at the required recovery method.

An instrumented Docker cross-check in crosscheck.py confirmed eight sampler iterations and 384 conditional image evaluations for an exam, exact reuse of decoded midpoints, and agreement of all six scores with independent reductions to 1e-13 absolute and relative tolerance. See results/crosscheck.log.

The frozen model uses a three-channel local transform and learned patch context to predict noise from paired images, latent state and noise level. Private train.py uses seed 513, deterministic CPU execution and a separate synthetic patch distribution. Training produced 19,003 float32 state values, serialized in state-dict order without metadata. Reconstruction uses no stochastic sampling. This tests the inference mechanism with reduced spatial and model scale. Performance on clinical scans is unknown.

## Reference

The acquisition stage forms a graph from direct and conjugate Fourier observations. Integer translation searches initialize a robust circular phase fit with temporal projection. Complex robust combination and overlap-add transform shrinkage balance noise against boundary detail. The second stage estimates the location, scale and relative orientation of both ventricular blood pools across the cine stack. Temporal regularization and continuous through-plane trajectories drive separate local image warps. Intensity compensation reduces the prior's tendency to expand the bright region. The frozen network consumes both warped views from a zero initial state. A biased first generation also changes the next round's estimates. The outcome trades anatomical detail against temporal coherence, intensity fidelity and regional blood area.

## Calibration

The development seed is 71131. After fixing the method, bounds and profiles, the independent run changed only the seed to 4980173. All values below are errors. Headroom is 100 × (cap − observed) / cap. Comparisons use full precision. The worst column measures the binding regime for each axis independently.

|Lock|Axis|Cap|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
|mean|Anchor|0.01125|0.009193248|18.28%|0.009183959|18.36%|
|mean|Missing|0.02135|0.01742016|18.41%|0.01734409|18.76%|
|mean|Edge|0.0164|0.01338874|18.36%|0.0133016|18.89%|
|mean|Cine|0.0169|0.01378069|18.46%|0.01367418|19.09%|
|mean|Blood|0.0683|0.05565254|18.52%|0.05534949|18.96%|
|mean|Regional area|17.6|14.27117|18.91%|14.24254|19.08%|
|max|Anchor|0.0145|0.01179505|18.65%|0.01181109|18.54%|
|max|Missing|0.0235|0.01911732|18.65%|0.01891931|19.49%|
|max|Edge|0.0179|0.01456069|18.66%|0.01389891|22.35%|
|max|Cine|0.02|0.01627351|18.63%|0.01578212|21.09%|
|max|Blood|0.075|0.06099878|18.67%|0.06058921|19.21%|
|max|Regional area|20.5|16.5564|19.24%|16.21444|20.91%|

All 24 exams in each reference run passed the discrete checks for finite CPU float32, dimensions, conditioning range [0,1], initial state range [−10,10], output range [0,1] and exact anchor preservation. There is no numerical slack for these boolean checks. The public smoke passed before implementation in import mode and after installation in hook mode.

## Docker evidence

|Run|Seconds|Peak MiB|600 s factor|Reward|
|---|---:|---:|---:|---:|
|dev1|49|1046.6|12.2×|1.0|
|dev2|55|1042.6|10.9×|1.0|
|fresh1|49|1047.5|12.2×|1.0|
|fresh2|58|1045.1|10.3×|1.0|
|nop|9|765.7|66.7×|0.0|
|standalone_bypass|9|768.1|66.7×|0.0|
|decoupled_or_static|50|1013.9|12.0×|0.0|
|strong_competent_baseline|53|1036.6|11.3×|0.0|

Both repetitions of each suite returned identical volume bytes and regime scores. Development SHA-256 was `65f5f0c713ef5efcacff67974ed488c86db0fa0b9e206b48eb77d32b3c1ba240`. Fresh SHA-256 was `998caa50b24343c3ce1afa19fdfc09f9c78d961679d754b6e05eddf17a6ed236`.

The private full, check and run scripts record the exact build tag and resource flags. Runs used network isolation, two CPUs, the four requested thread variables and a 3 GiB cgroup limit with no extra swap. Peak comes from memory.peak for the whole container and includes both processes. Seconds include interpreter startup and use the shell's whole-second clock. The inner 570 second guard and Harbor's 600 second timeout both exceed four times the longest reference run. Validation used direct Docker runs of tests/test.sh. No frontier-agent trial is claimed.

## Control discrimination

The untouched workspace and standalone reconstruction both hit the unimplemented recovery hook. The static control averages magnitude images and supplies unregistered endpoint conditioning. The strong solver gets the full reference acquisition estimator, including robust phase recovery, temporal modeling, complex fusion and transform shrinkage. It uses bidirectional multiscale dense polynomial optical flow, iterated halfway inverse mapping, consistency weighting, original-view blending and intensity calibration with the same frozen generator. It is evaluated through the same methods and receives no penalty for code structure.

|Control or cap|Anchor|Missing|Edge|Cine|Blood|Regional area|
|---|---:|---:|---:|---:|---:|---:|
|Pooled cap|0.01125|0.02135|0.0164|0.0169|0.0683|17.6|
|Static pooled|0.0546169|0.04846051|0.03191871|0.04118712|0.1175949|42.72897|
|Strong pooled|0.009193248|0.02505399|0.01666319|0.01745902|0.08357345|30.60616|
|Regime cap|0.0145|0.0235|0.0179|0.02|0.075|20.5|
|Strong 0|0.006557617|0.02067485|0.01463555|0.01440649|0.07039577|**25.63482**|
|Strong 1|0.008097694|0.02216917|0.01558135|0.01680354|0.07157532|**24.0207**|
|Strong 2|0.01096445|**0.0254872**|0.01657285|0.01625518|**0.08397247**|**33.93855**|
|Strong 3|0.008866075|0.02225855|0.01587069|0.01627495|0.07176379|**29.53908**|
|Strong 4|0.007687322|**0.02441778**|0.01637896|0.01445593|**0.08273947**|**28.39897**|
|Strong 5|0.009904203|**0.02706132**|0.01766568|0.01956162|**0.09052786**|**27.92899**|
|Strong 6|0.009662154|**0.02673159**|0.01713084|0.01833497|**0.09245147**|**32.13286**|
|Strong 7|0.007304409|**0.02637318**|0.01701806|0.01812109|**0.08791032**|**35.2077**|
|Strong 8|0.01179505|**0.02447547**|0.01687039|0.01914664|**0.07949018**|**24.24218**|
|Strong 9|0.008966244|**0.0286035**|**0.01824414**|0.01813401|**0.09431585**|**36.56985**|
|Strong 10|0.009988702|**0.02441564**|0.01641828|0.01883772|**0.08049758**|**32.70798**|
|Strong 11|0.01052505|**0.0279797**|0.01757152|0.01917611|**0.09724135**|**36.9523**|

Bold cells exceed regime caps. The strong control exceeds at least two axes in 9 of 12 regimes. Full precision logs are under results/. The benchmark establishes mechanical separation from these controls. Independent solver difficulty remains for Role B.
