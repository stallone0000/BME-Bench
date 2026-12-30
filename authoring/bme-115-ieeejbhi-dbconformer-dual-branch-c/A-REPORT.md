# Round 4 discrimination repair

Role B’s four-stage weighted L-BFGS-B solver reproduced 77/77 checks, reward 1.0 and pooled gain error 0.00615660864728286 on the pre-repair suite. Its threshold for 15% oracle clearance would have been at least 0.00616917. The earlier Role C audit concerned a different grader. The current suite has 12 subjects, 72 windows, 24 integration and decision checks, 52 continuous comparisons and a resource guard.

## Change and rationale

The same digitizer now experiences 30 settling events per 20-channel window, or 42 during heavy transient exposure, versus 2 or 7 previously. Each event lasts 18 samples. Even counting every overlap and isolated spike separately gives at most 886 of 20,480 entries. Faults occur after the analog detector, independent of clipping. Fitting them as scalp activity biases the inferred analog state, including the gain carried into the next window. The extra draws advance the subject RNG, so later packets also change. All subjects and windows count. The public envelope specifies the response, noise strata, observability selection over 60 subarrays, balanced bank sampling, censoring, timing and decoder boundaries. The mask does not mark these faults.

The reference alternates nonlinear fitting with sparse correction of residual jumps and settling responses over available entries. It compares reductions in residual energy, revisiting overlaps after subtracting each candidate. It receives no event labels. The nonlinear solve differentiates the interpolated detector through later blocks, eliminates local pickup and bridge changes, and uses preconditioned conjugate gradients in the permitted spectrum with a modal power estimate. It carries the gain and delay state until the next pilot, including over censored samples.

The preserved upstream EA_online updates the submitted covariance through both cap configurations. Loaded symmetric whitening drives the calibrated temporal and electrode embeddings, both encoders, normalized electrode pooling and fused classification. A worker verifies one covariance call and captures the six module calls. The parent independently recomputes whitening, traces, logits and weights on submitted input and replays clean input with a byte-identical graph and checkpoint. verify_r4.py checks the pinned helper, nine unmodified classes and the exact Role B optimizer files. PROVENANCE.md records the paper mapping. This CPU phantom has no clinical decision thresholds or patient data.

## Reproduction

Build the environment using the dev tag in run_r4.sh. From this directory run `bash run_r4.sh final_dev1 oracle` and repeat with final_dev2. Use `bash run_r4.sh release_fresh1 oracle 3141593` and repeat with release_fresh2. For controls, prefix the output name with final_ and give the exact control name as the second argument. The dev seed base is 837911. Subject indices add 997 each. The calibration set also used 1931011. Independent holdout changes the base for every random draw including the montage, analog parameters, signals, noise and dropouts. See results/r4 for raw per-window records. The archived pre-repair phantom is development/r4/original.py. All runs use automatic container removal, no network, two CPUs, 3 GiB including swap and zero GPU. Verifier seconds exclude candidate installation. Summed RSS sampling every 50 ms can miss brief spikes and double-count shared pages. The Docker memory limit applies throughout.

## Calibration log

The initial 3141593 draw passed 77/77 but bank gain error 0.007273638 cleared 0.0083 by only 12.36%. Bank losses erase four low-noise channels simultaneously. The final bank gain ceiling is 0.009, giving 19.18% clearance on that draw. Pooled gain was restored to 0.0068 and the combined weights ceiling tightened from 0.000019 to 0.0000178. No subjects were replaced. See results/r4/initial and results/r4/plan.txt. An additional independent seed base 5813099 was fixed before its first execution against the revised limits. Run it with output names release_check1 and release_check2. The extra draw passed. Pooled field and erased headroom were 24.59% and 24.59% against the provisional bounds. An intermediate revision tightened those two limits to 0.0264 and 0.0444 for every subject draw. That tightening used the additional draw. Its first evaluation used the precommitted limits. No subject, seed, oracle, score definition or per-session bound changed in response to the extra draw.

Private audit_r4.py checks spatial and frequency support, bridge and pilot identities, witness span with delay carry, detector and gain interpolation, strata, mask fill and workload ranges. See results/r4/audit-*.log. The frozen model smoke returned the expected (1,8,40), (1,20) and (1,2) telemetry after installation. certify_r4.py independently sums the recorded per-window contributions and checks each table limit and sign decision.


## Worker startup and resource verification

The original separate interpreter startup cost became significant under load. With simultaneous Docker jobs the earlier launcher took 126–146 seconds on the paired runs. The final launcher uses a clean multiprocessing fork server preloading only Torch and NumPy, with verifier imports and session generation confined to the main process. Each child loads workspace code anew after obtaining its private pipes. The parent still checks a final commit before sending the next packet. The shared library server and resource tracker count towards sampled RSS. Release measurements use the two-CPU quota with affinity to the host performance cores in the private Docker script. The task itself imposes no affinity. The 540-second guard and 600-second external timeout are unchanged. The final_ directories contain the final control and oracle evidence. The release_ directories contain the runs immediately before centering pooled limits. Unprefixed directories retain the prior launcher results for comparison.

The blind release pair uses seed base 7129391 and output names final_blind1 and final_blind2. This full regeneration came after the provisional limit and code freeze recorded in results/r4/release.sha256. See results/r4/plan.txt for the draw sequence.

The blind draw passed 77/77 but had more than 24% clearance on three pooled axes. To center the engineering targets, divide each original development pooled error by 0.8 and round to the nearest 0.00001 (0.00000001 for weights). This gives 0.02582, 0.04302, 0.00666 and 0.00001195. The decision to recenter followed the blind run. The formula uses only development scores. No extra fault, seed or score selection was performed. The reference, generator and grader are identical across that change except for the single pooled limits row in phantom.py. See development/r4/precenter.py and results/r4/final.sha256. Both dev and blind were rerun twice with the centered limits, along with all four controls. The two intermediate stress pairs (3141593 and 5813099) are rescored from their raw Docker outputs using the same final limits.

## Docker results

| Run | Reward | Pass | Fail | Correct confident signs / eligible | Verifier s | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 77 | 0 | 46 / 46 | 98.832 | 1968652288 |
| dev2 | 1.0 | 77 | 0 | 46 / 46 | 83.006 | 1979146240 |
| blind1 | 1.0 | 77 | 0 | 58 / 58 | 79.827 | 1976250368 |
| blind2 | 1.0 | 77 | 0 | 58 / 58 | 80.997 | 1976102912 |
| nop | 0.0 | 1 | 76 | 0 / 0 | 4.236 | 567058432 |
| standalone_bypass | 0.0 | 1 | 76 | 0 / 0 | 10.550 | 1695154176 |
| decoupled_or_static | 0.0 | 25 | 52 | 46 / 46 | 16.943 | 1803218944 |
| strong_competent_baseline | 0.0 | 46 | 31 | 46 / 46 | 151.239 | 1906216960 |

Both final pairs and both intermediate pairs matched all case records and all 72 numerical window records exactly within each pair. Slowest oracle had 6.07× external and 5.46× internal time allowance. Peak oracle RSS clearance was 38.56%. The sign rule is exact with no reversals or ties allowed at the confidence boundary. Integration and resource checks are binary.

The untouched workspace fails the edit check. The standalone decoder fails the Backbone check. The static projection removes witnesses and uses unit gains. The strong control is byte-identical to b-controls/r3/weighted. It uses analytic gradients, inverse variance weights, spectral regularization, four robust continuation stages of up to 150 bounded iterations each and full electronics carry.

## Continuous comparisons

Headroom is 100 × (1 − error / ceiling). Numbers below are rounded for display only.

| Regime | Axis | Ceiling | Dev | % | 3141593 | % | 5813099 | % | Blind | % | Strong dev | Strong result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bridging | field | 0.0278 | 0.02209301 | 20.53 | 0.0225112 | 19.02 | 0.02103931 | 24.32 | 0.022003 | 20.85 | 0.04498129 | fail |
| bridging | erased | 0.045 | 0.03422753 | 23.94 | 0.03708528 | 17.59 | 0.03367725 | 25.16 | 0.03611685 | 19.74 | 0.08287062 | fail |
| bridging | gain | 0.0083 | 0.006456251 | 22.21 | 0.005524131 | 33.44 | 0.003741819 | 54.92 | 0.006388742 | 23.03 | 0.007491191 | pass |
| bridging | weights | 1.54e-05 | 9.156625e-06 | 40.54 | 9.324411e-06 | 39.45 | 9.444328e-06 | 38.67 | 1.111206e-05 | 27.84 | 1.486626e-05 | pass |
| transients | field | 0.0278 | 0.01802713 | 35.15 | 0.01782959 | 35.86 | 0.01789006 | 35.65 | 0.01699202 | 38.88 | 0.03433514 | fail |
| transients | erased | 0.045 | 0.02909678 | 35.34 | 0.02807282 | 37.62 | 0.02936034 | 34.75 | 0.02635563 | 41.43 | 0.05765082 | fail |
| transients | gain | 0.0083 | 0.005532007 | 33.35 | 0.00410302 | 50.57 | 0.005794555 | 30.19 | 0.005345401 | 35.60 | 0.007227638 | pass |
| transients | weights | 1.54e-05 | 8.194784e-06 | 46.79 | 9.909506e-06 | 35.65 | 9.311056e-06 | 39.54 | 9.853112e-06 | 36.02 | 1.489826e-05 | pass |
| outages | field | 0.0278 | 0.01685609 | 39.37 | 0.01916449 | 31.06 | 0.01957175 | 29.60 | 0.01878964 | 32.41 | 0.0291191 | fail |
| outages | erased | 0.045 | 0.02887822 | 35.83 | 0.03426672 | 23.85 | 0.03393047 | 24.60 | 0.03349111 | 25.58 | 0.04944431 | fail |
| outages | gain | 0.0083 | 0.004593989 | 44.65 | 0.003928985 | 52.66 | 0.003916297 | 52.82 | 0.004633358 | 44.18 | 0.006783274 | pass |
| outages | weights | 1.54e-05 | 6.681731e-06 | 56.61 | 8.481358e-06 | 44.93 | 9.077589e-06 | 41.05 | 8.116233e-06 | 47.30 | 1.145794e-05 | pass |
| delay | field | 0.0278 | 0.01931148 | 30.53 | 0.0164221 | 40.93 | 0.01643805 | 40.87 | 0.01603793 | 42.31 | 0.03703256 | fail |
| delay | erased | 0.045 | 0.03225752 | 28.32 | 0.02454752 | 45.45 | 0.02525638 | 43.87 | 0.02647947 | 41.16 | 0.06288247 | fail |
| delay | gain | 0.0083 | 0.004978042 | 40.02 | 0.005334566 | 35.73 | 0.005423094 | 34.66 | 0.004303236 | 48.15 | 0.006331322 | pass |
| delay | weights | 1.54e-05 | 8.54587e-06 | 44.51 | 8.237441e-06 | 46.51 | 7.207672e-06 | 53.20 | 6.654144e-06 | 56.79 | 1.307781e-05 | pass |
| bank | field | 0.037 | 0.02387708 | 35.47 | 0.02260994 | 38.89 | 0.02600338 | 29.72 | 0.02096358 | 43.34 | 0.05462642 | fail |
| bank | erased | 0.071 | 0.04309249 | 39.31 | 0.03940839 | 44.50 | 0.04915733 | 30.76 | 0.03603791 | 49.24 | 0.09958539 | fail |
| bank | gain | 0.009 | 0.004727789 | 47.47 | 0.007273638 | 19.18 | 0.005778663 | 35.79 | 0.004742965 | 47.30 | 0.006258469 | pass |
| bank | weights | 1.88e-05 | 1.14546e-05 | 39.07 | 1.148087e-05 | 38.93 | 1.214386e-05 | 35.41 | 1.033224e-05 | 45.04 | 2.064634e-05 | fail |
| rebound | field | 0.0278 | 0.01858284 | 33.16 | 0.01759963 | 36.69 | 0.01754207 | 36.90 | 0.0181091 | 34.86 | 0.02661632 | pass |
| rebound | erased | 0.045 | 0.02956764 | 34.29 | 0.02808518 | 37.59 | 0.0290714 | 35.40 | 0.02993718 | 33.47 | 0.04185632 | pass |
| rebound | gain | 0.0083 | 0.005174148 | 37.66 | 0.005159364 | 37.84 | 0.00548616 | 33.90 | 0.005505847 | 33.66 | 0.006916357 | pass |
| rebound | weights | 1.54e-05 | 1.067789e-05 | 30.66 | 1.03621e-05 | 32.71 | 1.020076e-05 | 33.76 | 9.665312e-06 | 37.24 | 1.410465e-05 | pass |
| base | field | 0.0278 | 0.01890159 | 32.01 | 0.01769491 | 36.35 | 0.01767287 | 36.43 | 0.01700587 | 38.83 | 0.03439639 | fail |
| base | erased | 0.045 | 0.03048994 | 32.24 | 0.02704431 | 39.90 | 0.02844807 | 36.78 | 0.02730442 | 39.32 | 0.05830389 | fail |
| base | gain | 0.0083 | 0.003982606 | 52.02 | 0.004689999 | 43.49 | 0.005332995 | 35.75 | 0.005439048 | 34.47 | 0.006315476 | pass |
| base | weights | 1.54e-05 | 7.516119e-06 | 51.19 | 9.160958e-06 | 40.51 | 9.322724e-06 | 39.46 | 6.670986e-06 | 56.68 | 1.035208e-05 | pass |
| dense | field | 0.0278 | 0.02154859 | 22.49 | 0.02037727 | 26.70 | 0.01959131 | 29.53 | 0.02143349 | 22.90 | 0.04915612 | fail |
| dense | erased | 0.045 | 0.03503344 | 22.15 | 0.03273029 | 27.27 | 0.03099108 | 31.13 | 0.03306491 | 26.52 | 0.08189768 | fail |
| dense | gain | 0.0083 | 0.004798415 | 42.19 | 0.003887409 | 53.16 | 0.00473539 | 42.95 | 0.004495989 | 45.83 | 0.006960257 | pass |
| dense | weights | 1.54e-05 | 9.524103e-06 | 38.16 | 9.303004e-06 | 39.59 | 9.624066e-06 | 37.51 | 1.135114e-05 | 26.29 | 1.880719e-05 | fail |
| eye | field | 0.0255 | 0.01735119 | 31.96 | 0.01660993 | 34.86 | 0.01761933 | 30.90 | 0.01785604 | 29.98 | 0.02957309 | fail |
| eye | erased | 0.045 | 0.02768143 | 38.49 | 0.02721015 | 39.53 | 0.02827683 | 37.16 | 0.02810321 | 37.55 | 0.04842717 | fail |
| eye | gain | 0.0087 | 0.006808728 | 21.74 | 0.006567027 | 24.52 | 0.005277258 | 39.34 | 0.007116295 | 18.20 | 0.006888875 | pass |
| eye | weights | 1.4e-05 | 1.012787e-05 | 27.66 | 9.693708e-06 | 30.76 | 7.895775e-06 | 43.60 | 8.109031e-06 | 42.08 | 1.252898e-05 | pass |
| muscle | field | 0.0255 | 0.01568144 | 38.50 | 0.01878609 | 26.33 | 0.01799551 | 29.43 | 0.01676696 | 34.25 | 0.02889057 | fail |
| muscle | erased | 0.045 | 0.02381383 | 47.08 | 0.03142773 | 30.16 | 0.02741313 | 39.08 | 0.02751805 | 38.85 | 0.04602299 | fail |
| muscle | gain | 0.0087 | 0.004429726 | 49.08 | 0.005119062 | 41.16 | 0.006777408 | 22.10 | 0.004459917 | 48.74 | 0.006092155 | pass |
| muscle | weights | 1.4e-05 | 8.257846e-06 | 41.02 | 9.261392e-06 | 33.85 | 9.793822e-06 | 30.04 | 7.488794e-06 | 46.51 | 1.634129e-05 | fail |
| both | field | 0.0255 | 0.01679012 | 34.16 | 0.01761785 | 30.91 | 0.01573023 | 38.31 | 0.01705549 | 33.12 | 0.0356036 | fail |
| both | erased | 0.045 | 0.02708883 | 39.80 | 0.02723019 | 39.49 | 0.02453574 | 45.48 | 0.02632276 | 41.50 | 0.05741067 | fail |
| both | gain | 0.0087 | 0.005383823 | 38.12 | 0.004903925 | 43.63 | 0.004212679 | 51.58 | 0.005547588 | 36.23 | 0.007045025 | pass |
| both | weights | 1.4e-05 | 8.481738e-06 | 39.42 | 9.045476e-06 | 35.39 | 5.880947e-06 | 57.99 | 7.510832e-06 | 46.35 | 1.48936e-05 | fail |
| combined | field | 0.042 | 0.03293229 | 21.59 | 0.0336438 | 19.90 | 0.02978072 | 29.09 | 0.02988302 | 28.85 | 0.0772564 | fail |
| combined | erased | 0.075 | 0.0580077 | 22.66 | 0.06288715 | 16.15 | 0.05280605 | 29.59 | 0.05256187 | 29.92 | 0.1390339 | fail |
| combined | gain | 0.0087 | 0.006311898 | 27.45 | 0.005136236 | 40.96 | 0.005494363 | 36.85 | 0.007325108 | 15.80 | 0.008552816 | pass |
| combined | weights | 1.78e-05 | 1.387029e-05 | 22.08 | 1.30656e-05 | 26.60 | 1.284095e-05 | 27.86 | 1.198157e-05 | 32.69 | 2.478414e-05 | fail |
| pooled | field | 0.02582 | 0.02065713 | 20.00 | 0.02057914 | 20.30 | 0.02013419 | 22.02 | 0.01975472 | 23.49 | 0.04248417 | fail |
| pooled | erased | 0.04302 | 0.03441522 | 20.00 | 0.03477191 | 19.17 | 0.03386027 | 21.29 | 0.03273418 | 23.91 | 0.07385548 | fail |
| pooled | gain | 0.00666 | 0.005330639 | 19.96 | 0.005225245 | 21.54 | 0.005231304 | 21.45 | 0.005529827 | 16.97 | 0.00693508 | fail |
| pooled | weights | 1.195e-05 | 9.557686e-06 | 20.02 | 9.860934e-06 | 17.48 | 9.570121e-06 | 19.92 | 9.246826e-06 | 22.62 | 1.605058e-05 | fail |

The weighted control failed at least one axis in 11 subjects, including 11 with at least two failed axes. Per-subject limits guard tails. Pooled limits bind across the workload.
