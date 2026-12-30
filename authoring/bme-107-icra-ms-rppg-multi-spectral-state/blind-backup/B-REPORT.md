# Independent grading report for bme-107-icra-ms-rppg-multi-spectral-state

**Needs Role A repair.** The classical estimator passed all 78 numerical limits, all 36 clip checks, integration, replay and memory. Only three of four negative controls were rejected. The closest pass was pooled rate at 0.3425103577107627 bpm against 0.37 bpm. The closest regime limit was fast-flow increment at 0.13061021874338127 against 0.155.

Recalibrate difficulty using independent held-out scans and the classical control below. In particular, evaluate harder time-varying rate and shutter schedules with reduced regional observability. Document the intended operating range and test for separation on two or more axes while retaining oracle margin. The current result establishes a discrimination failure on these draws. It makes no claim about performance on other draws.

## Blind review and integration

The original ten public hashes matched. I found no identifying provenance in the public surface or substantive contract ambiguity. The Dockerfile inherits root from bmebench-base-neuro-signal:arm64. I set the missing allow_internet flag to false and updated its public handoff hash. The final native pair ran with that policy. Previous files were moved intact to previous.xeM5Gk before replacement. The seven files in b-freeze.sha256 were frozen before solution inspection. No scoring limits or workloads changed after that point.

A persistent unprivileged worker receives fresh sample arrays. AST comparison permits changes only within the two requested bodies. The parent checks calibration and scan integrity, imports trusted source copies and executes both RGB and NIR through differential normalization, convolution, fusion and sequence scans for H(P) and H(Q). The worker receives H(P) to estimate rate. The contract permits using P alone. A shuffled replay checks determinism. Invalid shape, dtype, nonfinite values, physical bounds, input mutation, instrument state changes, crashes and timeouts fail closed. The suite checks malformed outputs. The contract defines no required behavior on malformed sensor dictionaries.

The memory monitor samples summed resident memory for the grader and worker session about every 120 ms. Shared pages can be counted twice and shorter peaks can escape observation. No GPU is assigned. The 570 s internal watchdog leaves Harbor time for cleanup.

## Workloads

Each family uses three independent deterministic draws with seed components 382401, family index and replicate index. All include log-density exposure integration, unequal fixed transit delays, three harmonics, respiratory gain, cardiac-band illumination, Gaussian noise, coherent highlights and sparse corruptions. Family indices follow this order.

| Family | Stress |
|---|---|
| wander | Smooth sinusoidal rate drift plus a ramp |
| acceleration | Alternating 6 bpm/s ramps |
| red_dropout | Prolonged red loss and a shorter NIR outage |
| infrared_rescue | 45 frames with no visible channels |
| glare | Four coherent 5 by 5 specular patches |
| stagger | Wider, asynchronously drifting shutters |
| occlusion | Missing whole frames and partial spatial masks |
| fast_flow | Common rate near 155 bpm |
| slow_flow | Common rate near 65 bpm |
| heterogeneous | Spatially varying noise with a 16-fold multiplier range |
| interference | Strong near-fundamental illumination fluctuations |
| combined | Broad shutters, missing data, glare and occlusion |

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verify seconds | Exceptions | Peak sampled KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 117 | 0 | 24.138641 | 0 | 1238296 |
| nop | 0.0 | 2 | 1 | 3.474548 | 0 | 1086120 |

The 600 s limit provides 24.86 times the oracle verification duration. Native logs are under synth/b-verify-jobs/bme-107-icra-ms-rppg-multi-spectral-state-oracle and the corresponding -nop job.

## Private controls

Run bash authoring/bme-107-icra-ms-rppg-multi-spectral-state/b-controls/run followed by the control name from the repository root. Counts cover executed checks. An invalid submission stops at its first fatal error.

| Control | Pass | Fail | Total | Reward | Result |
|---|---:|---:|---:|---:|---|
| nop | 2 | 1 | 3 | 0.0 | Zero pulse variance |
| standalone-bypass | 0 | 1 | 1 | 0.0 | Replacement reader rejected by AST check |
| naive | 39 | 78 | 117 | 0.0 | Regional green medians and static rate fail every numerical limit |
| strong-competent-baseline | 117 | 0 | 117 | 1.0 | All regimes and pooled axes pass |

The classical control uses seven Huber reweighting steps to regress regional signals and illumination separately per camera. It fuses the shutter equations using marginal inverse variances and a third-difference penalty. A local linear chirp fit profiles three harmonic quadratures per region, then interpolates rate with a cubic spline. No ground truth, seeds or case identifiers enter that estimator. No numbered previous round was supplied.

## All numerical limits

Headroom equals 100 times one minus oracle error divided by the ceiling. The smallest margin exceeds 15% and is well above the preferred 15–24% range. Values below use the stored float representations.

| Check | Oracle | Classical | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|
| pooled/pulse | 0.010387754812748267 | 0.03857201757388914 | 0.068 | 84.72% |
| pooled/increment | 0.016527490369845344 | 0.08275660226623306 | 0.113 | 85.37% |
| pooled/contrast | 0.0188204630283121 | 0.07672987126699449 | 0.108 | 82.57% |
| pooled/response | 0.0012005839830130866 | 0.017271484210132745 | 0.031 | 96.13% |
| pooled/rate | 0.06669904893716198 | 0.3425103577107627 | 0.37 | 81.97% |
| pooled/change | 0.09230126671656357 | 0.23630170221195362 | 0.41 | 77.49% |
| wander/pulse | 0.011083534040359735 | 0.031933583221796645 | 0.093 | 88.08% |
| wander/increment | 0.018178145444994357 | 0.07052578117055258 | 0.155 | 88.27% |
| wander/contrast | 0.018827078495059314 | 0.06009648284051298 | 0.165 | 88.59% |
| wander/response | 0.001639471139135984 | 0.006760140647652106 | 0.104 | 98.42% |
| wander/rate | 0.08767941139551659 | 0.3187080552371702 | 0.62 | 85.86% |
| wander/change | 0.11421466753420066 | 0.20810574315506067 | 0.63 | 81.87% |
| acceleration/pulse | 0.009311952357906767 | 0.02909171996722959 | 0.093 | 89.99% |
| acceleration/increment | 0.012899298079981187 | 0.06751964717812077 | 0.155 | 91.68% |
| acceleration/contrast | 0.018076004145856573 | 0.06144664658309764 | 0.165 | 89.04% |
| acceleration/response | 0.0005688319883192886 | 0.015008018280968058 | 0.104 | 99.45% |
| acceleration/rate | 0.07085413023849559 | 0.40129280650489196 | 0.62 | 88.57% |
| acceleration/change | 0.09782526241032219 | 0.26261758622933606 | 0.63 | 84.47% |
| red_dropout/pulse | 0.010110303552005125 | 0.03823499210605874 | 0.093 | 89.13% |
| red_dropout/increment | 0.01516967796525119 | 0.07143715037822286 | 0.155 | 90.21% |
| red_dropout/contrast | 0.01973231647575872 | 0.08190564643879583 | 0.165 | 88.04% |
| red_dropout/response | 0.0007884055139547597 | 0.015245046400648795 | 0.104 | 99.24% |
| red_dropout/rate | 0.07652020845569281 | 0.4748940888780417 | 0.62 | 87.66% |
| red_dropout/change | 0.11385132046237191 | 0.35340891702467553 | 0.63 | 81.93% |
| infrared_rescue/pulse | 0.010493358457137503 | 0.04757919298914909 | 0.093 | 88.72% |
| infrared_rescue/increment | 0.014943529036085581 | 0.09665273129398914 | 0.155 | 90.36% |
| infrared_rescue/contrast | 0.01951335429769618 | 0.09375907656728193 | 0.165 | 88.17% |
| infrared_rescue/response | 0.0004952313143032905 | 0.034638712109389215 | 0.104 | 99.52% |
| infrared_rescue/rate | 0.07709838576053933 | 0.29190831294697955 | 0.62 | 87.56% |
| infrared_rescue/change | 0.10080059355135107 | 0.22378880392060338 | 0.63 | 84.00% |
| glare/pulse | 0.010573278833108142 | 0.04599182213789146 | 0.093 | 88.63% |
| glare/increment | 0.016583629171798873 | 0.07754896870719452 | 0.155 | 89.30% |
| glare/contrast | 0.01880490595801098 | 0.08461603150841453 | 0.165 | 88.60% |
| glare/response | 0.0033114029501605247 | 0.02769546844020702 | 0.104 | 96.82% |
| glare/rate | 0.07319114613140339 | 0.3718872289235007 | 0.62 | 88.19% |
| glare/change | 0.10641986247171907 | 0.265370009534041 | 0.63 | 83.11% |
| stagger/pulse | 0.011327639816490508 | 0.03815531740837238 | 0.093 | 87.82% |
| stagger/increment | 0.017824655912867884 | 0.08140634951414444 | 0.155 | 88.50% |
| stagger/contrast | 0.02133230245029069 | 0.07409125215397712 | 0.165 | 87.07% |
| stagger/response | 0.0006637991740349921 | 0.01036366066711858 | 0.104 | 99.36% |
| stagger/rate | 0.04914597576650992 | 0.31328964669845527 | 0.62 | 92.07% |
| stagger/change | 0.06797937916995979 | 0.21522171843813434 | 0.63 | 89.21% |
| occlusion/pulse | 0.010797635358222715 | 0.03752147722802775 | 0.093 | 88.39% |
| occlusion/increment | 0.01607543787053391 | 0.08112235828494473 | 0.155 | 89.63% |
| occlusion/contrast | 0.021250466226515913 | 0.08272586832247837 | 0.165 | 87.12% |
| occlusion/response | 0.0003460623537051566 | 0.015766610487594868 | 0.104 | 99.67% |
| occlusion/rate | 0.06936567244775821 | 0.26321388619593766 | 0.62 | 88.81% |
| occlusion/change | 0.10270490946161222 | 0.1898075838997635 | 0.63 | 83.70% |
| fast_flow/pulse | 0.01018883150300017 | 0.05925804302886358 | 0.093 | 89.04% |
| fast_flow/increment | 0.016854519499682013 | 0.13061021874338127 | 0.155 | 89.13% |
| fast_flow/contrast | 0.014149134470631748 | 0.10371532100526248 | 0.165 | 91.42% |
| fast_flow/response | 0.00025168423198388784 | 0.011308568496026461 | 0.104 | 99.76% |
| fast_flow/rate | 0.05917181728972215 | 0.27951956226876734 | 0.62 | 90.46% |
| fast_flow/change | 0.08838962883150232 | 0.1977346918758355 | 0.63 | 85.97% |
| slow_flow/pulse | 0.009306356885097986 | 0.03643256081155483 | 0.093 | 89.99% |
| slow_flow/increment | 0.015677999854214312 | 0.09299288511532376 | 0.155 | 89.89% |
| slow_flow/contrast | 0.01907348126832791 | 0.08354537868103201 | 0.165 | 88.44% |
| slow_flow/response | 0.0018730962276422385 | 0.0139322811322005 | 0.104 | 98.20% |
| slow_flow/rate | 0.05499133632148654 | 0.18004158742311546 | 0.62 | 91.13% |
| slow_flow/change | 0.07333453797995647 | 0.143652199930894 | 0.63 | 88.36% |
| heterogeneous/pulse | 0.006931747209805314 | 0.021372505837787093 | 0.093 | 92.55% |
| heterogeneous/increment | 0.009851009142054277 | 0.05300475958556735 | 0.155 | 93.64% |
| heterogeneous/contrast | 0.013376110120589516 | 0.04340842858454568 | 0.165 | 91.89% |
| heterogeneous/response | 0.00031015950329453074 | 0.006664449405256012 | 0.104 | 99.70% |
| heterogeneous/rate | 0.041739045676160956 | 0.44716770291407554 | 0.62 | 93.27% |
| heterogeneous/change | 0.06429081770985025 | 0.24498511573206425 | 0.63 | 89.80% |
| interference/pulse | 0.011020184420439732 | 0.03227651018814776 | 0.093 | 88.15% |
| interference/increment | 0.01820994870064869 | 0.07760386841750626 | 0.155 | 88.25% |
| interference/contrast | 0.01824656528206568 | 0.061013860566389244 | 0.165 | 88.94% |
| interference/response | 0.001219972381039584 | 0.014810428436590417 | 0.104 | 98.83% |
| interference/rate | 0.06786350433150379 | 0.32982046316369734 | 0.62 | 89.05% |
| interference/change | 0.08900932437362663 | 0.2165102391126118 | 0.63 | 85.87% |
| combined/pulse | 0.013508235319405528 | 0.04501648596179055 | 0.093 | 85.48% |
| combined/increment | 0.026062033760031873 | 0.09265450880584909 | 0.155 | 83.19% |
| combined/contrast | 0.023463837148941968 | 0.09043446195214584 | 0.165 | 85.78% |
| combined/response | 0.002938891018582801 | 0.03506442601794091 | 0.104 | 97.17% |
| combined/rate | 0.0727679534311544 | 0.43838095137451916 | 0.62 | 88.26% |
| combined/change | 0.08879489664229016 | 0.31441781769042354 | 0.63 | 85.91% |
