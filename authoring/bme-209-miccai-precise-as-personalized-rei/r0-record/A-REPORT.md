# Round 0 engineering report

Task `bme-209-miccai-precise-as-personalized-rei` belongs to T10_TDST, physics-robotics. This is an offline, CPU-only ARM64 benchmark. The seed's provisional GPU slot was unnecessary. All timed results below are from clean Docker containers on the prescribed base under the 3 GiB cgroup limit. No hosted agent trial was run.

## Scientific scope and integration

The supplied study reader operates at the actual pre-extracted prototype similarity boundary. The four slots preserve PLAX1, PLAX2, PSAX1, PSAX2. The 40-channel phantoms represent four prototype groups with overlapping ordinal signatures, an ambiguity channel group and slot-specific variation. Failed attempts have the original all-0.5 representation. The benchmark does not claim that the phantoms reproduce the private population or that scanner probabilities, thresholds or timing are clinically validated.

The upstream six-layer study model, eight attention heads, positional parameters, CLS pooling and trained classification head produce every release grade. The executable Torch forward, attention, residual and feed-forward implementations remain in `environment/afa/reader.py`. The starter extends the upstream simulator and replaces the single-history reader prediction entry with a batched interface to repair. No raw video, stochastic DDQN fitting or external weights are needed. See PROVENANCE.md for mapping, adaptations, license caveat and original checkpoint identity. Retain UPSTREAM-LICENSE with the internal authoring package and resolve the conflicting license files before any external distribution.

`validate.sh` compares all 625 slot states per profile with a strict original-checkpoint load and actual upstream masking and forward code. Maximum absolute logit difference over 15,000 states across both final suites was zero. The smallest gap between the two largest logits was 0.001685 on development and 0.003956 on the fresh draw, safely above twice the requested tolerance. The grader checks reader and weight hashes, reconstructs the frozen logits outside the submission process, and scores these independent grades. Replacing only an unrelated entry point leaves the required package unimplemented.

## Coupled design

The policy must account for unobserved grade and drifting acoustic state under three distinct patient mixtures. A prior failed attempt still changes the next emission context, consumes its position and advances time. Slot evidence can be identical in the reader while posterior risk, future visibility and remaining clock differ. Referral averts grade error at a service cost. Extending the study can change the frozen grade in either direction. Each population has explicit diagnostic and capacity scales supplied with the profile. Acquisition and terminal costs internalize the study-level accuracy versus effort trade-off. Both release guards and the deadline are hard constraints on every row.

The reference computes the joint law over ordered interventions and window changes with tensor contraction. It builds per-terminal loss vectors for all twelve population/metric pairs. Backward pricing over legal actions supplies deterministic policy columns to a restricted minimax linear program. Mixture weights are conditioned on the actions reaching each history before conversion into a common behavioral policy. The verifier independently uses observation-specific matrix products, recomputes grade and posterior, and propagates policy reach separately from evidence. No sample trajectories or timing measurements enter scoring.

There are 18,321 ordered rows per profile, 219,852 per suite and 5,936,004 joint entries per suite. The twelve profiles vary long- versus short-axis visibility, late fatigue, window persistence, transition loss, false brightening, understated restriction and scan speed. Within profiles the model changes with depth, view order and outcomes. The fresh suite independently regenerates patient mixtures, calibrated response banks, slot quality and acquisition periods for the same profile families. No service scales were fitted to its outputs.

## Calibration and adversarial checks

The initial uniform service assumptions allowed a four-step optimization over average cohort losses to pass. Distinct population budgets now represent screening error pressure, significant-case misses, access to definitive assessment and scan capacity. Rounded profile scales were set on development only. An initial 53-second speed-adjusted guard was inactive. The final 47.8-second speed-adjusted guard excludes acquisition edges on every profile, 352–848 per development profile and 64–848 on the independent draw. No deadline enters the public smoke as a hidden stress example.

The final suite seeds are 2130 and 2519620143. The second seed was independently drawn after freezing the final generator. The two verifier trees differ only in that seed. The interface check covers just one artificial profile. The private `fault.sh` probe verified rejection of premature referral, release after dropout only, a repeated slot, each of the two posterior guard violations, a possible deadline overrun, incorrect logits, a transposed joint law, a row-sum fault and nonfinite output. See `final-results/fault.log` and `final-results/parity.log`.

## Oracle margins

Values are worst-population budget ratios. Headroom is 100 × (ceiling − score) / ceiling. The program equalizes competing active constraints, so the four ratios coincide to reported precision. Each column is computed separately in the verifier.

| Suite and lock | Ceiling | Ordinal error | Significant misses | Referral | Weighted time |
|---|---:|---:|---:|---:|---:|
| dev mean | 1 | 0.814152377 (18.58%) | 0.814152377 (18.58%) | 0.814152377 (18.58%) | 0.814152377 (18.58%) |
| dev peak | 1.018 | 0.815161340 (19.93%) | 0.815161340 (19.93%) | 0.815161340 (19.93%) | 0.815161340 (19.93%) |
| fresh mean | 1 | 0.803256088 (19.67%) | 0.803256088 (19.67%) | 0.803256088 (19.67%) | 0.803256088 (19.67%) |
| fresh peak | 1.018 | 0.844516018 (17.04%) | 0.844516018 (17.04%) | 0.844516018 (17.04%) | 0.844516018 (17.04%) |

All discrete checks are exact pass/fail with no slack allowance. Both repeats of each suite had zero malformed rows, zero forbidden actions, zero repeated clips, zero unsupported releases and zero terminal-mass failures. All required reads and joint tables passed. The SHA-256 digest of the full logit, joint and policy buffer matched for every corresponding profile on repeat.

| Execution | Reward | Verifier seconds | Peak cgroup bytes | Timeout factor |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 12.073 | 754806784 | 49.7× |
| dev2 | 1.0 | 15.777 | 755372032 | 38.0× |
| fresh1 | 1.0 | 13.924 | 754704384 | 43.1× |
| fresh2 | 1.0 | 14.142 | 755298304 | 42.4× |
| nop | 0.0 | 6.667 | 629346304 | 90.0× |
| standalone_bypass | 0.0 | 4.750 | 634724352 | 126.3× |
| decoupled_or_static | 0.0 | 8.232 | 724922368 | 72.9× |
| two_step | 0.0 | 9.051 | 756375552 | 66.3× |
| strong_competent_baseline | 0.0 | 12.681 | 755601408 | 47.3× |

## Negative controls

The untouched starter and separate-package bypass leave the imported reader at a single 1×3 output. The bypass installs the full solution in a sibling namespace. The static policy takes one fixed complementary pair with safe release or referral. The two-step policy solves the robust problem over all contingent plans with at most two attempts. The strongest control uses the same frozen reader, exact full tree, complete safety checks and four-attempt optimization as the oracle. Its master minimizes the largest of four population-averaged normalized losses. It can randomize and adapt after every acquisition. It fails both pooled diagnostic ceilings and both individual diagnostic caps on profiles 0, 1, 5, 7, 11. It exceeds the significant miss cap in all twelve.

| Control | Reward | Mean ratios in contract order | Peak ratios in contract order | Profiles failing ≥2 axes |
|---|---:|---|---|---:|
| nop | 0.0 | shape rejection | shape rejection | — |
| standalone_bypass | 0.0 | shape rejection | shape rejection | — |
| decoupled_or_static | 0.0 | 3.523966614, 7.582945934, 0.537889042, 0.358457650 | 7.358817922, 12.376984834, 0.893759546, 0.417958764 | 12 |
| two_step | 0.0 | 1.125998499, 1.125998499, 1.125998499, 0.343205552 | 1.246901155, 1.246901155, 1.246901155, 0.413090022 | 12 |
| strong_competent_baseline | 0.0 | 1.022372920, 1.227507131, 0.736898670, 0.729137228 | 1.139165037, 1.356393539, 0.768955323, 0.805770496 | 5 |

| Profile | Dev oracle maximum | Fresh oracle maximum | Strong error | Strong misses | Strong referral | Strong time |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.814143322 | 0.802020012 | 1.102346946 | 1.230914259 | 0.720637762 | 0.734196759 |
| 1 | 0.812960967 | 0.844516018 | 1.139165037 | 1.356393539 | 0.690325018 | 0.792848166 |
| 2 | 0.813669557 | 0.796180098 | 0.954946605 | 1.188333607 | 0.743656377 | 0.668957911 |
| 3 | 0.814375302 | 0.812531363 | 1.017532811 | 1.263726837 | 0.748498532 | 0.756579548 |
| 4 | 0.814123115 | 0.771579841 | 0.926098705 | 1.151985949 | 0.768955323 | 0.684633459 |
| 5 | 0.815053232 | 0.838326623 | 1.097364757 | 1.193858124 | 0.743708886 | 0.805770496 |
| 6 | 0.814407981 | 0.764998494 | 0.953253583 | 1.165451375 | 0.746839460 | 0.662816652 |
| 7 | 0.812832882 | 0.790293488 | 1.051559166 | 1.303579212 | 0.752454388 | 0.755628614 |
| 8 | 0.815161340 | 0.812810155 | 1.017800376 | 1.270097097 | 0.727164479 | 0.723065622 |
| 9 | 0.814211957 | 0.789760582 | 1.006722306 | 1.246669635 | 0.733830745 | 0.720571854 |
| 10 | 0.815035528 | 0.790148702 | 0.959875474 | 1.190877788 | 0.745306928 | 0.704067255 |
| 11 | 0.813853338 | 0.825907678 | 1.041809275 | 1.168198145 | 0.721406144 | 0.740510400 |

## Reproduction

Build the task environment with the mandated development tag `bmebench-a-bme-209-miccai-precise-as-personalized-rei:dev`. The final ARM64 build ID was `sha256:7e865c7ff98686d5f25559d22f6ad81b0cdd6ec0f23fb09b5ac6293acc3519c8`. Run `./final.sh dev1 dev2 fresh1 fresh2 strong_competent_baseline two_step decoupled_or_static nop standalone_bypass` here. The runner mounts each installer read-only and calls the actual verifier with networking off, two CPUs, all four requested thread variables set to two, and no GPU. Oracle runs include the smoke before verifier timing. Logs are in `final-results/`. The private scripts `./validate.sh` and `bash fault.sh` check source parity and verifier faults. The ordinary Harbor task includes only the development suite. Fresh data regeneration is private.
