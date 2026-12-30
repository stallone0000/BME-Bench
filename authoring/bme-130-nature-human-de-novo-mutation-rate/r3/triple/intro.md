# Role A cohort repair

## Counterexample and resolution

The prior conditional law allowed different case mixes. The active verifier combined the independent draw with earlier loss bounds. I verified the archived modules against r2/controls.sha256 and the B control, then reproduced 896/896 and reward 1.0 in Docker. See r3/logs/before.log and r3/original. On that same draw the winner's pooled inheritance of 0.11152121321104913 and change of 0.07381854961745313 already exceed the new pooled limits of 0.10605 and 0.07145. This comparison uses the same formulas. There is no retrospective assignment of new strata to old panels.

The contract now specifies every covariate range, window spacing and endpoint outage, burst pattern, assay probability, sibling mix and chromosome boundary case. The generator crosses window density, phase stability, clone frequency, assay dropout and offspring linkage with 60 families per combination. Each of ten overlapping levels includes 960 chromosomes. Each chromosome enters the pooled scope once. There are 1920 panel checks, two integration checks and 66 numerical gates. Missing results fail closed.

## System and reference

The public driver constructs sibling subsets, corrects alternative-carriage orientation and derives correspondence distances from the installed transition weights. It evaluates both diploid length orderings for all parental assignments. The reference uses those arrays for joint inference across sibling transmissions, parental phase, tract history, offspring linkages and shared repeat errors. Its signed change calculation allows a tract boundary to cancel a backbone switch. Child probabilities integrate shared allele assignment and parental clone transmission. The trio depth mask applies after inference. The rate denominator counts two transmitted copies per callable locus. PROVENANCE.md maps these operations to the paper and repository and identifies simulator extensions.

The grader stages only the two extended modules and the protected driver. Operator entry and identity checks give execution evidence. They cannot prove how an arbitrary implementation uses intermediate values. Three unprivileged workers with distinct UIDs each receive one 640-panel batch in separate directories. All input streams exclude labels. The parent adds the eight raw totals for each cell before computing any metric. A separate whole-history calculation on a small family agreed with the oracle to within 1.8e-14. Perfect labels gave zero loss on every development panel. Checks covered six malformed outputs, class ties and double penalties for wrong signed calls. See r3/check.log, dense.py and check.py.

## Calibration and verification

The 640-family pilots exposed material variation in losses between random draws. The first two calibration batches (834685 and 871241) gave only 10.58% room on paired rate when checked on 1936773374. Including that third batch in calibration still left just 5.75% room on low-clone change for 3142436251. Both runs passed the binary test. Neither qualifies as independent validation of the final limits. See first/ and second/ for prior limits and receipts.

A two-batch pilot gave a minimum margin of 13.48% on 1818686600 and 2018206802 (pair.log). Those draws also became calibration data. The final suite has three independent 640-family batches sharing the same two CPUs. The development suite uses 834685, 3142436251 and 871241. For each gate pin.py takes the mean of the four single-batch losses and the paired pilot loss weighted twice, then divides by 0.80 and rounds to five decimals. The final validation suite uses three new independent seeds drawn after freezing. Logs named pilot, pilotStrong and calibrate used temporary nonbinding limits and provide measurements only. The final task manifest is r3/freeze.sha256. Only the generator seed triple changes in the fresh containers. The two runs for each suite must have identical gate records. Headroom is 100 times one minus loss divided by ceiling. All decisions use unrounded losses.

Docker ran offline with two CPUs, memory and memory plus swap both capped at 3 GiB, zero GPU and a 512 MiB limit per worker. Timings cover test.sh through exit. These are direct Docker trials. No new Harbor trial is claimed.

