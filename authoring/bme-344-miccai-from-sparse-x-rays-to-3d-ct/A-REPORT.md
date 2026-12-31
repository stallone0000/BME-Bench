# Role A verification report

## Scope and critical path

The task recovers calibrated water attenuation and row-dependent detector displacement from incomplete transmission data. It is a reduced-scale phantom experiment. It does not establish diagnostic performance or reproduce results on human CTs. See PROVENANCE.md for the article, equations, source correspondence, training and deviations. The public repository subset has no identifying citations. The upstream checkout was left intact.

The frozen local denoiser and three residual attention blocks predict noise and volume jointly at ten reverse times. worker.py always enters diffusion.reconstruct and the protected sampler in image_noise_diffusion.py. Each step differentiates a multiview detector residual at the clean estimate, feeds measurement guidance into the signed predictor and restores the noise level with the variance corrector until the final clean estimate. The task replaces the cone-beam renderer with a parallel transmission experiment. Reference views anchor the detector-frame ambiguity. The solver supplies the differentiable projector and stateful conditioning in two code modules. Protected source and weights are hashed. A separate process generates phantoms, checks a forward projection and two directional derivatives per case, sends only measurements and probes to the worker, and scores the returned arrays. No alternate entry point is consumed. This is interface isolation. A container-root adversary lies outside the test model.

The reference alternates robust registration of displaced profiles with a weighted population shape fit. It evaluates discrete shift intervals with continuous fits and smooths the row trace while allowing slips. At finer scales the clean head and its projection residual condition accelerated, constrained voxel refinement with spatial variance weights and a smooth edge penalty. The solution never sees the phantom generator or true drift. The static method trades accuracy for simplicity. The strong control uses the same exact differentiable projector and robust interval calibration, ten alternating rounds with the frozen network, spatially adaptive population shrinkage, a robust data term with scale continuation, accelerated projected iterations and smoothed 3D total variation. It uses marginal voxel variance in place of the reference's joint shape coefficients.

## Regimes and acceptance

Each suite has 72 volumes, 12 regimes of six with stratified bone density. Protocols in tests/acquire.py vary coverage, dose, jitter, gain-independent additive scatter, corruption, clustered missing columns and row motion. Group numbers below are zero-based in generator order. See environment/CONTRACT.md for units, masks and exact equal-case scoring. The five columns are volume RMS, lung MAE, bone MAE, clean projection RMS and free displacement RMS. Every pooled cap and each of the 60 regime caps is mandatory.

Headroom is 100 × (cap − error) / cap. Worst compares the largest regime mean with the common ceiling. Development uses seed 33119. A calibration replication with seed 6582771 passed but produced just 10.77% and 12.84% margin on the original worst lung and projection locks. Those ceilings were changed from 86 to 90.5 and 0.271 to 0.280 before drawing the final independent stress suite (seed 81506294). No pooled cap, algorithm, fixture distribution or weight changed for the final check. holdout/ differs from the packaged verifier only by the seed. The stress suite tests new anatomy and acquisition draws from the same protocols.

| Lock | Cap | Development | Margin | Fresh | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| mean Volume HU | 70 | 56.884220 | 18.74% | 57.234326 | 18.24% |
| mean Lung HU | 80 | 65.003382 | 18.75% | 66.076054 | 17.40% |
| mean Bone HU | 133 | 108.203642 | 18.64% | 108.574547 | 18.37% |
| mean Projection | 0.241 | 0.195307 | 18.96% | 0.195394 | 18.92% |
| mean Drift | 0.104 | 0.083761 | 19.46% | 0.083453 | 19.76% |
| max Volume HU | 76 | 61.052922 | 19.67% | 59.722420 | 21.42% |
| max Lung HU | 90.5 | 68.824954 | 23.95% | 70.106463 | 22.53% |
| max Bone HU | 149 | 119.928495 | 19.51% | 116.286128 | 21.96% |
| max Projection | 0.28 | 0.219009 | 21.78% | 0.220581 | 21.22% |
| max Drift | 0.16 | 0.130442 | 18.47% | 0.131510 | 17.81% |

All four clean runs met the hard interface gates on 72/72 cases each, with 720/720 valid shift and volume pairs, 72/72 independent forward comparisons and 144/144 gradient comparisons. Hard constraints have no percentage allowance. Reference shifts stay locked and all returned values are finite and in range.

## Measured execution

Fresh offline ARM64 containers used the specified dev tag, two CPUs, all four thread variables set to 2 and a 3 GiB cgroup limit. The small matrices use single-thread numerical pools inside verification. The benchmark needs no GPU slot. CUDA was used separately to train the supplied weights once. The table reports verifier-process elapsed seconds and cgroup memory. Output digests cover the contiguous bytes of every final volume and shift field in test order.

| Run | Reward | Seconds | Peak MiB | Output SHA-256 |
| --- | ---: | ---: | ---: | --- |
| dev2 | 1.0 | 47.497 | 484.97 | 8ad15234c4f5fc8319c24528c74ec02f5292df8139987c862d7934954c2bd17d |
| dev3 | 1.0 | 47.118 | 484.41 | 8ad15234c4f5fc8319c24528c74ec02f5292df8139987c862d7934954c2bd17d |
| hold1 | 1.0 | 56.421 | 484.18 | 76d200a89b3b103cf09b151dc70a60762b2b25cb03a0d8060ad867020c253172 |
| hold2 | 1.0 | 48.32 | 484.32 | 76d200a89b3b103cf09b151dc70a60762b2b25cb03a0d8060ad867020c253172 |

The 600 s verifier limit provides 10.63× the slowest measured reference time. The online score has no timing component within the limit. Public smoke passed with the solution installed.

## Negative controls

| Control | Reward | Pooled errors in metric order | Pooled misses | Regimes missing ≥1 / ≥2 |
| --- | ---: | --- | --- | ---: |
| nop | 0.0 | Missing detector implementation | Interface failure | n/a |
| standalone_bypass | 0.0 | Missing detector implementation | Interface failure | n/a |
| decoupled_or_static | 0.0 | 208.120317 / 160.432049 / 257.939872 / 1.200734 / 0.865649 | Volume HU, Lung HU, Bone HU, Projection, Drift | 12 / 12 |
| strong_competent_baseline | 0.0 | 73.678083 / 86.999344 / 167.539959 / 0.273424 / 0.135062 | Volume HU, Lung HU, Bone HU, Projection, Drift | 11 / 5 |

The untouched starter raises at the required forward call. The standalone ridge reconstruction installs a separate callable, which cannot service that call. Both fail before quantitative grading. The static control uses regularized linear inversion of each clean prediction's residual at fixed zero motion. The numerical controls complete all groups.

| Group | Development | Fresh | Strong control | Strong ceiling misses |
| ---: | --- | --- | --- | --- |
| 0 | 56.460002 / 66.632320 / 106.683667 / 0.196657 / 0.020527 | 59.460594 / 68.329995 / 112.438592 / 0.202429 / 0.025136 | 69.312794 / 91.691346 / 182.096548 / 0.248056 / 0.035655 | Lung HU, Bone HU |
| 1 | 57.622236 / 67.631780 / 105.800576 / 0.200905 / 0.062849 | 58.313646 / 70.106463 / 107.617658 / 0.200252 / 0.067027 | 69.847551 / 84.927150 / 153.020367 / 0.255161 / 0.112791 | Bone HU |
| 2 | 52.687106 / 58.965563 / 103.972300 / 0.174836 / 0.116485 | 55.654798 / 63.889189 / 103.058600 / 0.185281 / 0.120076 | 65.596475 / 71.895434 / 144.821269 / 0.236945 / 0.162024 | Drift |
| 3 | 57.665850 / 67.578018 / 102.004497 / 0.203505 / 0.065931 | 57.411194 / 68.758838 / 114.438440 / 0.199275 / 0.064580 | 75.475504 / 97.916490 / 173.306178 / 0.290887 / 0.110721 | Lung HU, Bone HU, Projection |
| 4 | 56.061372 / 64.609956 / 105.133568 / 0.186605 / 0.087810 | 58.465724 / 64.916340 / 107.400974 / 0.191246 / 0.093956 | 73.274464 / 85.185265 / 156.466983 / 0.264376 / 0.131234 | Bone HU |
| 5 | 54.068371 / 59.292228 / 101.215054 / 0.182816 / 0.033644 | 55.565340 / 66.778998 / 107.295460 / 0.189358 / 0.033615 | 67.016518 / 79.725175 / 157.604497 / 0.243735 / 0.093266 | Bone HU |
| 6 | 60.080966 / 66.404653 / 112.082591 / 0.219009 / 0.100569 | 58.988674 / 69.690370 / 116.286128 / 0.220581 / 0.086874 | 82.934253 / 99.006515 / 201.304401 / 0.333049 / 0.158458 | Volume HU, Lung HU, Bone HU, Projection |
| 7 | 54.576179 / 64.305853 / 108.277989 / 0.181954 / 0.113078 | 55.543946 / 63.376298 / 111.719635 / 0.184144 / 0.102958 | 73.371047 / 86.638407 / 171.250648 / 0.269666 / 0.157750 | Bone HU |
| 8 | 56.400787 / 64.310439 / 108.729506 / 0.180681 / 0.074657 | 56.156042 / 63.430819 / 106.321953 / 0.182625 / 0.076316 | 74.218367 / 83.960065 / 153.939178 / 0.262775 / 0.140315 | Bone HU |
| 9 | 60.430318 / 68.824954 / 119.928495 / 0.214478 / 0.116074 | 57.135293 / 63.771818 / 108.326862 / 0.202722 / 0.108929 | 81.291915 / 94.256040 / 190.635985 / 0.316134 / 0.190782 | Volume HU, Lung HU, Bone HU, Projection, Drift |
| 10 | 55.504533 / 64.553550 / 108.940057 / 0.185988 / 0.083066 | 54.394238 / 61.918607 / 101.968927 / 0.176863 / 0.090460 | 69.387094 / 75.526051 / 143.420873 / 0.241166 / 0.131130 | none |
| 11 | 61.052922 / 66.931267 / 115.675402 / 0.216252 / 0.130442 | 59.722420 / 67.944907 / 106.021335 / 0.209952 / 0.131510 | 82.411014 / 93.264194 / 182.612574 / 0.319142 / 0.196620 | Volume HU, Lung HU, Bone HU, Projection, Drift |

## Reproduction

Build the task environment as bmebench-a-bme-344-miccai-from-sparse-x-rays-to-3d-ct:dev and run the private check.sh with dev2 dev3 hold1 hold2 nop standalone_bypass decoupled_or_static strong_competent_baseline smoke as positional arguments. The script mounts the solution and tests read-only and uses a new disposable container for each run. Detailed measurements are under results/. All public hashes are in PUBLIC-HANDOFF.md. The discrimination evidence is from these controls. A frontier-agent trial has not been run.
