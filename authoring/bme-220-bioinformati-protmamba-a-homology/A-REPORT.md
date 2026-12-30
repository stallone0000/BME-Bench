# Role A · Evolution Round 2

## Scope and verdict

Ready for blind Role B review. The source is the solved __round-1 archive. Earlier reports numbered by internal repair attempt remain historical. The prior B report was reviewed in full. This round reuses its private development families and integration harness, with fresh grading logic for live replay, bandwidth and both cache channels. Independent blind cases remain for Role B.

PROVENANCE.md records the checkout and scope. The upstream tokenizer, positioned batch and span splitter still produce the packed family. Both embeddings enter the frozen CPU calibration. All four starter modules match the archived bytes. The switched replay and storage constraints are benchmark extensions on synthetic activations. No pretrained weights, biological prediction or external data are involved.

## Structural changes

* The two fixed readers share a stream with a third reader that toggles precision after checkpoint unions and uses full precision before moved targets. Its state survives the switch and drives the pair integrator, moved readout, checkpoint disagreement and handoff. Earlier innovations therefore affect later chains.
* A single clock event now tests two signed projections simultaneously. One reads a fixed state at lag 16. The other reads live context at lag 16 and, after two same-clock events, subtracts a scaled lag-48 state. Both errors are squared after pooling. A low error in the old scalar projection leaves the live difference uncontrolled.
* Each pair can issue at most two stored refinements during any eight consecutive tokens, including across tiles or chains. The per-lane limit of four per tile still applies. Compression is offline. The grader advances all three readers causally from the decoded bytes. The shared port, fixed storage, two CPUs and memory cap are the resource constraints.
* The grader checks six unweighted suite means and every individual family before rounding. The 12 input regimes are organized into four groups of three. Both the vocabulary and the only public smoke case remain unchanged. The contract states the archive rules, recurrence, clock warm-up, handoff weights, limits and binary decision.

## Reproduction of the solved strategy

The trial ended in XyD9B5J. Its artifact directory contained no workspace snapshot. The preserved implementation in a-controls/r1_winner/ comes from replaying the completed source edits. round2/recover.py verifies the 12 edit commands against the original rollout, the four final sizes against its file listing and the reconstructed files byte for byte against the control. The native optimizer uses a quadratic future cost, triangular search, scalar pair-list joins and profile retries. Only the install wrapper is new.

The original grader gave this recovered implementation 42/42 and 1.0. All 72 unrounded per-family measurements matched the original Harbor receipt. On the hardened grader it returned legal per-record byte encodings but exceeded the shared bandwidth limit and both delayed ceilings in all 12 regimes. Even ignoring the port, all six pooled numerical errors fail.

## Reference and tests

The native reference maintains six 19-component pair states and tracks the two most recent refinement events per pair alongside tile counts. It propagates relaxed quadratic costs backward, branches in a width-256 search, evaluates up to three further discrete tokens, and joins two tables of three-pair sums in two dimensions. It retains the previous snapshots for the older live subtraction. Prices adapt separately to each clock within each family. This is a feasible heuristic with no optimality guarantee.

round2/fit1 exposed a warm-up indexing disagreement at the second full query. The contract and scorer now begin differencing at the third query of each clock. The independent scalar decoder verified 20 lengths from 27 to 1024, both clock starts and warm-ups, switches, moved overrides, all six errors when defined, peak excursion and cross-tile issue expiry. The former N=64 probe serialized to 66 tokens and was corrected to 64. The internal early stop now matches the published 580 seconds.

Development and a separate calibration draw informed the limits. The 14 task files were hashed before generating validation.seed. The first draw satisfying public size and density constraints was accepted before encoding. Fresh strings, spans and calibration keys use the same strata, covering short chains, long and phase-aligned sequences, composition shifts, repeats and uneven relocation. The two runs of each suite matched exactly on all twelve archive hashes, measurements and peaks. The development and validation archive hash sets are disjoint.

## Docker evidence

All final runs used the local ARM64 compbio image with the prescribed task tag, offline networking, two CPUs, all four thread variables set to two, 4 GiB memory, automatic removal and a cleanup trap. The image was removed after verification. The verifier timer includes import and replay. The separate oracle install and public smoke run precede the timer. RSS is the larger of self and child peaks.

| Run | Reward | Checks passed | Failed scored cases | Seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|
| archived-check | 1.0 | 42/42 | 0/12 | 134.255 | 702360 |
| dev-1 | 1.0 | 42/42 | 0/12 | 85.411 | 840832 |
| dev-2 | 1.0 | 42/42 | 0/12 | 67.189 | 841260 |
| validation-1 | 1.0 | 42/42 | 0/12 | 77.740 | 833432 |
| validation-2 | 1.0 | 42/42 | 0/12 | 41.557 | 832552 |
| r1_winner | 0.0 | 14/42 | 12/12 | 129.946 | 702708 |
| strong_competent_baseline | 0.0 | 35/42 | 6/12 | 106.172 | 841692 |
| two_step_mpc | 0.0 | 28/42 | 12/12 | 147.662 | 842376 |
| integer_only | 0.0 | 33/42 | 8/12 | 72.338 | 846052 |
| decoupled_or_static | 0.0 | 11/42 | 12/12 | 5.020 | 592012 |
| standalone_bypass | 0.0 | 17/42 | 12/12 | 80.039 | 844004 |
| nop | 0.0 | 5/42 | 12/12 | 0.257 | 511832 |

Worst reference time gives 6.79× against 580 seconds. Measured margins range from 18.42% to 21.82%. Margin is 100 × (1 − measured / ceiling). Each maximum uses the largest of twelve individual measurements. The peak row uses the hard component limit.

| Axis | Suite cap | Dev mean | Margin | Fresh mean | Margin | Family cap | Dev max | Margin | Fresh max | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Switch | 0.00216 | 0.001746691 | 19.13% | 0.001688597 | 21.82% | 0.00239 | 0.001924217 | 19.49% | 0.001892785 | 20.80% |
| Preview | 1.26e-07 | 1.019397e-07 | 19.10% | 1.016015e-07 | 19.36% | 1.29e-07 | 1.036496e-07 | 19.65% | 1.02822e-07 | 20.29% |
| Full | 1.26e-07 | 1.013218e-07 | 19.59% | 1.018483e-07 | 19.17% | 1.29e-07 | 1.023069e-07 | 20.69% | 1.042514e-07 | 19.18% |
| Shared | 0.0607 | 0.0486962 | 19.78% | 0.04841178 | 20.24% | 0.0686 | 0.05471533 | 20.24% | 0.05421927 | 20.96% |
| Moved | 0.0658 | 0.05278037 | 19.79% | 0.05259514 | 20.07% | 0.0722 | 0.05717782 | 20.81% | 0.05890187 | 18.42% |
| Handoff | 0.046 | 0.03676549 | 20.08% | 0.03654774 | 20.55% | 0.0479 | 0.03866912 | 19.27% | 0.03754646 | 21.61% |
| Peak | — | — | — | — | — | 1.56 | 1.266908 | 18.79% | 1.251132 | 19.80% |

## Control discrimination

| Pooled error | Switch | Preview | Full | Shared | Moved | Handoff |
|---|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.003272726 | 0.03403606 | 0.03377353 | 0.1434073 | 0.1000998 | 0.06197403 |
| strong_competent_baseline | 0.002310725 | 1.014012e-07 | 1.008511e-07 | 0.04834033 | 0.05347222 | 0.04027533 |
| two_step_mpc | 0.007777299 | 1.015968e-07 | 3.272235e-05 | 0.04636677 | 0.05502633 | 0.04375537 |
| integer_only | 0 | 1.022342e-07 | 1.021626e-07 | 0.05650711 | 0.07331862 | 0.03980678 |
| decoupled_or_static | 0.1174754 | 0.675327 | 0.5457183 | 37.08232 | 17.75377 | 2.683458 |
| standalone_bypass | 0.001746691 | 1.019397e-07 | 1.013218e-07 | 0.0486962 | 0.05278037 | 0.03676549 |

* strong_competent_baseline uses all three paths, both port constraints, width 384, two-step quadratic prediction with a terminal disagreement penalty, two extra discrete steps, adaptive prices and a two-dimensional join with 20 or 32 candidates per pair. It fails pooled switch error and 6 individual regimes across 3 groups. The individual failures are g1_short_homologs, g1_bimodal_fragments, g3_conserved_homologs, g3_low_complexity_repeats, g3_rare_alphabet_shift, g4_minimum_scale_dense.
* two_step_mpc uses the same wider search and two-step quadratic cost horizon with zero terminal value. Its failures cover all four groups. These observations do not establish that all possible short-horizon methods fail.
* integer_only uses the reference search restricted to integer choices. Switching disagreement vanishes, but moved-target fidelity fails.
* decoupled_or_static uses actual upstream packing and calibration and selects refinements by local reconstruction gain subject to both bandwidth limits. Accumulated state fails.
* standalone_bypass independently serializes the rows before using the full reference compressor. Its twelve archive hashes match the reference. Hook and perturbation tests reject the missing upstream operations. nop leaves the starter unchanged.

## Evidence locations

The private round2/ directory holds per-run results.json, reward.txt and logs, generator seeds, the frozen manifest, build receipts and scalar checks. Run python3 round2/proof.py from the authoring directory to check the receipts, regression and margins. round2run.sh and round2scalar.sh reproduce the container calls after rebuilding the specified tag. PUBLIC-HANDOFF.md records the ten public file hashes. The anonymity scan also checked solution and tests. No private case generator, thresholds beyond the public contract, oracle source or provenance is copied into the workspace.
