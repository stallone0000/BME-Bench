# Round 1 Role A verification

This task tests evidence retrieval in a synthetic molecular pathology archive. The extension leaves the graph, score and submission interface intact. Every citable ID comes from graph expansion. The assay review, instrument simulator and scoring limits are benchmark additions and have no validated diagnostic use. See PROVENANCE.md for the paper, official repository, scope and licensing.

## Why the previous strategy fails

The previous solver reconstructed accession overlap from graph diffusion, integrated date offsets and used joint sampling across one-to-one assignments with somatic read likelihoods. It treated each explicit patient assessment as available for release subject to source confidence. A linked assessment can now have too little amplifiable tumor material for release. A block can also be distinguishable through relative assay response when allelic and accession evidence alone are ambiguous.

The original winning module is in a-controls/r0_winner. The private check in r1/check_winner.py recovers the 15,144-byte source just before the final edit from the archived starter and Harbor transcript, then replays the final literal replacements. The result equals the entire preserved module, SHA-256 `6c99a473e51d2b46f233ff25973ecb216e620ad79979d49b9dd7949a5c878fb3`. The installer copies that file unchanged. The trial had reward 1.0. See r1/winner-check.log and the installed digest in the Docker log.

## System boundary and escalation

A chart includes five registered blocks, eight independently permuted paired-gene batches, fourteen low-depth identity loci and a twelve-probe fragment integrity panel. Each run evaluates 6,144 charts, 245,760 report links and 491,520 possible citations. The graph builds sentence, note, date, accession and gene relationships. Typed two-hop expansion supplies the annotated candidates. Residual propagation on the accession graph supplies the affinity matrix. Five core functions match their upstream syntax trees and the license matches byte for byte. See r1/source-check.log.

The hidden model combines clonal variation, noisy purity, beta-binomial read sampling, dropout, batch damage, accession confusion and date offsets with section-specific fragmentation and starting material. A plate has gain, length bias and probe effects. Calibration can jump within a chart. External controls measure these errors imperfectly. Block-specific control profiles persist across sections. Diagnostic target recovery varies by assay and specimen, with missing bulk measurements. The latent tumor fraction affects both identity reads and usable target yield. The verifier constructs gold IDs from physical ownership and latent yield before running the retriever.

The reference estimates plate effects and separates length trends from relative control profiles. It combines those profiles, purity, low-depth marker evidence, diffused context and uncertain dates in iterative assignments over all permutations. It pools section information across likely matches and combines recovery, bulk and length measurements to estimate target sufficiency. It then assigns rows subject to exclusivity and releases each gene selectively. It reads no seeds, hidden labels or regime identifiers. Different errors matter independently. A perfectly attributed sentence can use inadequate material. A wrong-block citation can cite adequate material. Withholding reduces both risks at the cost of recall.

The clinical gates use raw counts pooled across all regimes and the maximum of the twelve raw regime losses separately for each metric. There are no case-mix multipliers. Resource checks retain the two-worker 3 GiB RSS estimate, two CPUs and a 600-second verification timeout. The problem remains retrospective. Input copies isolate the evidence used for scoring from mutation in the submitted method. The smoke check contains only a tiny interface example.

## Verification protocol

The runner builds from the local ARM64 neuro-signal base, uses the requested image tag and thread limits, disables the network and enforces removal on exit. The test script pins each of its two workers to one numerical library thread. In each private container r1/audit.py also checks perfect releases, exhaustive releases, wrong-block rotations and 769 invalid outputs across all regimes. These auxiliary checks do not set the reward. Each scored run invokes tests/test.sh and saves results.json, reward.txt, installed module hash, run.log and a copy of the suite.

## Calibration and validation

Exploratory trials are separate from the frozen evidence. An initial pilot made the control fingerprint too informative. Section variability was increased and persistent block effects reduced. The linkage implementation stayed fixed after that pilot. A final policy adjustment affected only selective release. Development and additional calibration cohorts informed both sets of ceilings. The archive retains pilot runs including earlier limits, plus records of three superseded winner runs stopped during calibration. Interrupted runs are excluded from scoring. The primary results are in r1/gate. Earlier calibration and control runs are in r1/final-a and r1/review. For the blind runs only BASE_SEED changes. The check script verifies the suite files, submission digests, rewards, unrounded losses, clinical invariants, repeats and time margins.

Cohorts 461564175, 359769561, 438124000 informed the final ceilings. The last two pooled limits changed from 0.0470 to 0.0475 for Brier and from 0.0165 to 0.01676 for attribution. The latter lies between the largest calibration attribution rate divided by 0.85 and the smallest divided by 0.76 across development and these three cohorts under the earlier release policy. Worst-regime limits stayed fixed in that step.

The first evaluation of 117786158 with these limits passed, with 14.6% worst-regime negative miss headroom. The reference now gives a 5% higher benefit to a correctly linked qualified NEG in the release decision. On development this reduced pooled negative miss from 0.13679 to 0.13210 and increased insufficient release from 0.08518 to 0.08717. The earlier script is in r1/review/previous.sh. Neither link probabilities nor test criteria changed in this step.

Development seed 8137021 and independent seed 372977647 each ran twice against the final files. The independent seed was drawn after the final reference change. The initial independent run passed with 24.4% worst-regime Brier headroom. This prompted one stricter limit, from 0.0622 to 0.0618. The measured losses match exactly before and after this change. The validation charts were unseen by the reference, but this last tightening used their measured headroom. All 60 per-regime losses and 10 aggregate losses matched exactly within each pair. Headroom is 100 × (1 − loss / ceiling). Comparisons use full precision.

| Comparison | Ceiling | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Pooled link brier | 0.04750 | 0.036885 | 22.35% | 0.036938 | 22.24% |
| Pooled finding miss | 0.13100 | 0.104933 | 19.90% | 0.105217 | 19.68% |
| Pooled negative miss | 0.17000 | 0.132103 | 22.29% | 0.131742 | 22.50% |
| Pooled false attribution | 0.01676 | 0.012895 | 23.06% | 0.012760 | 23.86% |
| Pooled insufficient release | 0.10600 | 0.087171 | 17.76% | 0.086381 | 18.51% |
| Worst link brier | 0.06180 | 0.049955 | 19.17% | 0.047026 | 23.91% |
| Worst finding miss | 0.20300 | 0.170696 | 15.91% | 0.161886 | 20.25% |
| Worst negative miss | 0.25100 | 0.194459 | 22.53% | 0.197144 | 21.46% |
| Worst false attribution | 0.02290 | 0.017992 | 21.43% | 0.017885 | 21.90% |
| Worst insufficient release | 0.12800 | 0.104435 | 18.41% | 0.101376 | 20.80% |

| Validation cohort | Seed | Minimum margin | Maximum margin |
|---|---:|---:|---:|
| blind | 461564175 | 14.437% | 23.430% |
| second | 359769561 | 14.631% | 22.513% |
| postfreeze | 438124000 | 13.730% | 22.465% |
| unseen | 117786158 | 16.822% | 20.570% |

These four directory names reflect the order of earlier trials. All four cohorts contributed to calibration. The final independent checks are confirm and confirm-repeat. Headroom varies with sampling.

| Run | Checks passed | Reward | Seconds | Timeout factor | RSS estimate MiB |
|---|---:|---:|---:|---:|---:|
| dev | 32/32 | 1.0 | 91.716 | 6.54× | 278.79 |
| dev-repeat | 32/32 | 1.0 | 74.526 | 8.05× | 278.75 |
| confirm | 32/32 | 1.0 | 95.254 | 6.30× | 278.80 |
| confirm-repeat | 32/32 | 1.0 | 96.902 | 6.19× | 278.52 |
| blind | 32/32 | 1.0 | 71.880 | 8.35× | 278.81 |
| second | 32/32 | 1.0 | 85.695 | 7.00× | 278.75 |
| postfreeze | 32/32 | 1.0 | 96.484 | 6.22× | 278.73 |
| unseen | 32/32 | 1.0 | 90.269 | 6.65× | 278.75 |
| unseen-repeat | 32/32 | 1.0 | 83.808 | 7.16× | 278.26 |

## Negative controls

The following controls ran in Docker on all 6,144 development charts before the final Brier tightening. The private Docker check r1/audit-controls compares the verifier source and contract against the snapshots, permitting only this single stricter ceiling. It rechecks the final limits from all unrounded scores, verifies input hashes and records r1/gate/controls.json. Every control also failed at least one unchanged pooled gate. Times are those of the full runs. All passed interface, edge, order, determinism and memory checks. A regime fails if at least one raw clinical loss exceeds its ceiling. The columns after runtime are pooled losses.

| Control | Reward | Regimes failed | Seconds | Brier | Finding | Negative | Attribution | Insufficient |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 12/12 | 460.99 | 0.101193 | 0.105292 | 0.102454 | 0.037215 | 0.905227 |
| strong_competent_baseline | 0.0 | 10/12 | 68.22 | 0.073218 | 0.151561 | 0.181646 | 0.024357 | 0.079184 |
| decoupled_or_static | 0.0 | 1/12 | 44.93 | 0.036885 | 0.178461 | 0.215055 | 0.013508 | 0.096106 |
| standalone_bypass | 0.0 | 12/12 | 40.71 | 0.800000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| nop | 0.0 | 12/12 | 36.15 | 0.800000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| no_affinity | 0.0 | 9/12 | 92.40 | 0.098837 | 0.153188 | 0.182372 | 0.039954 | 0.078307 |

* The winning submission runs through the original interface without an adapter. Its failure measures the new clinical and linkage demands.
* The upgraded baseline integrates offset uncertainty, joint somatic evidence and exact one-to-one marginals. It uses pairwise Gaussian control profiles against the register and combines length regression with spike and bulk controls. Its remaining errors test the value of pooling repeated sections.
* The static control uses the complete reference link probabilities. It makes separate release decisions using bulk quantitation when available, length-based estimates otherwise and a fixed safety margin.
* The standalone control installs the complete previous reference in a separate module and smoke-tests that module. The original entry point remains untouched. The verifier scores the invoked class, so its results match the untouched starter.
* The no-op leaves the starter intact. The additional affinity ablation removes the accession score contribution while keeping the earlier molecular, calendar and review logic intact.

## Reproduction

Build the environment with the requested tag shown in r1/gate/build.log. From this private authoring directory use `./run solution replay-dev`, `./run solution replay-validation 372977647` or `./run r0_winner replay-winner`. Other control names work identically. The suite uses two CPU workers. No models, external datasets or downloads are needed.
