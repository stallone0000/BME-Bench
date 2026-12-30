# Role A · Round 1 · T05_CSB

Task `bme-227-bioinformati-sawfish-improving-lon` is ready for independent Role B verification. The graph component, its MIT notices, portable scalar alignment and the inherited chromosome representation are unchanged. This single CPU-only task uses the compbio-gpu ARM64 base. The archive and prior Role B and C reports refer to Round 0.

## What changed

Round 0 could be solved with independent, uniformly sampled long molecules and two previous founder columns. The new assay adds measured interval depth in two local haplotype bins, inherited losses and gains, unknown sample-specific label switches and noisy endpoint tags. Selection depends on every assayed junction on the same chromosome. After a split the sites instead sample independently under local capture weights. A tag concerns the final physical origin even if sequencing aliases that allele. Local scaffold uncertainty now connects distant sites across different molecules. A phase reset discards orientation information without allowing a change in the transmitted chromosome.

The hard physical constraints are the four founder paths and intact child transmissions, one junction per chromosome, interval copies fixed by inheritance, and conservation of expected copy signal across the two bins. The driver still aligns every template and observation with the bundled graph and routes sequence evidence only through the same pairs. The private provenance record identifies the upstream breakpoint, genotype, depth and Poisson emission code. The phased depth and pedigree law is a synthetic research extension. These scores have no clinical validation.

The binary reward requires four losses both pooled and in each of four disjoint groups. The pooled limits are tighter than the average group limits. An individually optimal genotype can conflict with the same family paths used for phase. Conditional cis probabilities are scored at truth heterozygotes regardless of the calls. The 16,000 records are shuffled with equal group sizes. The private groups stress repeat indels, heavy clipping and splits, child-enriched coverage, and parent-enriched coverage respectively. Groups include missing depth and local label resets. The public smoke checks only shapes and elementary probability invariants.

## Recovery proof

The recovered source is `a-controls/r0_winner/src/graph.cpp` with SHA-256 `b2072e6769a2f6a4b7fb9c67173b67d0540a75ac53db9b0683062d61946389bb`. The script `check-recovery` reproduced the archived edits, compared source bytes, ran the old verifier in Docker and matched all 52 metric records of trial 8iDMRwp at 1.0. See `recovery.log` and `r1-results/recovery`. The identical graph file compiled against the extended driver, completed all seven integrity, build, replay, resource and format checks, and failed every one of the 20 Round 1 accuracy tests.

## Controls on the frozen verifier

All controls install in a clean container. Every row uses the same 16,000 records and scoring script. The table reports pooled losses. The failure count excludes the pooled group.

| Control | Reward | Checks passed | Regimes failed | GErr | GBrier | Path | Cis |
|---|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 7/27 | 4/4 | 0.296763 | 0.398451 | 0.178565 | 0.173722 |
| strong_competent_baseline | 0.0 | 10/27 | 4/4 | 0.108487 | 0.151439 | 0.072990 | 0.072426 |
| decoupled_or_static | 0.0 | 7/27 | 4/4 | 0.305693 | 0.411800 | 0.199945 | 0.250000 |
| standalone_bypass | 0.0 | 7/27 | 4/4 | 0.715219 | 0.658701 | 0.498920 | 0.250000 |
| nop | 0.0 | 7/27 | 4/4 | 0.715219 | 0.658701 | 0.498920 | 0.250000 |
| depth_only | 0.0 | 7/27 | 4/4 | 0.211857 | 0.281239 | 0.133300 | 0.122412 |
| neutral_capture | 0.0 | 23/27 | 3/4 | 0.104009 | 0.147549 | 0.060786 | 0.040619 |

The strong control integrates all founder states, capture, split, sequence errors, endpoint labels and depth together. It marginalizes the two label assignments within each sample-site while allowing a new phase set at every site. It preserves multi-site sequence linkage and the same decision rule as the reference. Its measured scores and signed headroom follow.

| Group | GErr | GBrier | Path | Cis |
|---|---:|---:|---:|---:|
| 1 | 0.122245 (-2.30%) | 0.169212 (-0.13%) | 0.080693 (-17.29%) | 0.077924 (-83.13%) |
| 2 | 0.090684 (1.75%) | 0.127694 (3.41%) | 0.062125 (-12.75%) | 0.064638 (-63.23%) |
| 3 | 0.113407 (-0.90%) | 0.158938 (-0.21%) | 0.074737 (-19.39%) | 0.068907 (-126.30%) |
| 4 | 0.107625 (-0.58%) | 0.149930 (1.36%) | 0.074412 (-16.45%) | 0.078109 (-68.88%) |
| Pooled | 0.108487 (-2.15%) | 0.151439 (-0.62%) | 0.072990 (-18.39%) | 0.072426 (-84.76%) |

The decoupled control performs sequence-based family genotyping with a block-wide transmission choice and independent site likelihoods. The standalone control installs and exercises an external executable. The verifier compiles only the immutable dependencies and the graph source in a new directory, so that executable cannot replace the graph path. The nop control leaves the starter intact. Two additional ablations remove sequence information or set capture weights to unity while preserving the other observations. The uniform-capture variant passed 23 of 27 checks. The pooled cis limit and the cis limits in groups 1, 2 and 3 rejected it. Removing sequence evidence lost all 20 accuracy checks.

## Reference calculation and verification

The reference sums over single-indel placements on the graph paths. For a fixed pair of transmissions it maintains two founder columns and four scaffold bits. The transition factors into four binary changes. A forward filter and deterministic backward draws give joint family paths. The caller uses 512 draws, smooths conditional pair frequencies and iteratively aligns whole chromosome labels for a joint genotype and path loss. This is an approximate decision rule. No reported score is an exact Bayes bound.

An independent small-case check enumerates all 4,096 founder triples per transmission, all sample scaffold histories and the individual split origins. With and without span-two links the maximum discrepancy of the last-state probabilities and relative log evidence was below 1.1e−14. The maximum first-column frequency error across 100,000 draws per case was 0.00368. See `a-controls/check-r1.cpp`, `check-r1` and `audit-r1.log`. The starter and reference passed the smoke check.

Calibration used development seed 47182053 and a separate pilot at 582102. The thresholds, verifier and reference were frozen before drawing fresh seed 72164954. Validation changed only random seeds (boundary seed 72164956). The contract then received wording clarifications about branch lengths and interval copies. The final rebuilt image reproduced the original development stdout. The table shows measured losses and 100 × (1 − loss / ceiling). Decisions use unrounded losses.

| Seed set | Group | GErr | GBrier | Path | Cis |
|---|---|---:|---:|---:|---:|
| oracle | 1 | 0.095323 (20.23%) | 0.134940 (20.15%) | 0.054650 (20.57%) | 0.033243 (21.87%) |
| oracle | 2 | 0.073853 (19.99%) | 0.105610 (20.11%) | 0.044084 (19.99%) | 0.032117 (18.90%) |
| oracle | 3 | 0.090079 (19.86%) | 0.127649 (19.52%) | 0.050233 (19.76%) | 0.024698 (18.89%) |
| oracle | 4 | 0.086392 (19.26%) | 0.122072 (19.69%) | 0.051618 (19.22%) | 0.036593 (20.88%) |
| oracle | Pooled | 0.086410 (18.64%) | 0.122564 (18.56%) | 0.050146 (18.66%) | 0.031690 (19.16%) |
| fresh | 1 | 0.095387 (20.18%) | 0.135300 (19.94%) | 0.055210 (19.75%) | 0.034447 (19.04%) |
| fresh | 2 | 0.076007 (17.65%) | 0.108332 (18.05%) | 0.045332 (17.73%) | 0.032143 (18.83%) |
| fresh | 3 | 0.090175 (19.77%) | 0.127278 (19.75%) | 0.050402 (19.49%) | 0.024411 (19.83%) |
| fresh | 4 | 0.087749 (17.99%) | 0.124613 (18.02%) | 0.052688 (17.55%) | 0.037653 (18.59%) |
| fresh | Pooled | 0.087329 (17.77%) | 0.123880 (17.69%) | 0.050908 (17.42%) | 0.032192 (17.88%) |

| Run | Reward | Caller seconds | Full stdout SHA-256 |
|---|---:|---:|---|
| oracle | 1.0 | 25.336 | `bdd9361dc740556793a5870608392a79f7cd83e0e0256386dc84ac8e09d8131d` |
| repeat | 1.0 | 25.365 | `bdd9361dc740556793a5870608392a79f7cd83e0e0256386dc84ac8e09d8131d` |
| fresh | 1.0 | 24.6 | `64fa5f1d965aae783771d7d7890a25fab265eee716e1e3776f95c913b79df1c6` |
| fresh-repeat | 1.0 | 24.731 | `64fa5f1d965aae783771d7d7890a25fab265eee716e1e3776f95c913b79df1c6` |
| final | 1.0 | 26.295 | `bdd9361dc740556793a5870608392a79f7cd83e0e0256386dc84ac8e09d8131d` |

All 27 checks passed in every reference run. Observed loss headroom ranges from 17.42% to 21.87%. The slowest reference caller took 26.295 s of 470 s (17.87×). The final end-to-end Docker run including generation, compilation and scoring took 42.770 s of 600 s (14.03×). See `final-dev-r1.log`. These measurements apply to the tested seeds and machine.

## Reproduction and handoff

From this directory use `./run-r1 build`, then `./check-recovery`, `./check-r1`, `./run-r1 oracle oracle`, `./run-r1 oracle fresh 72164954`, and `./run-r1 NAME NAME` for each control in the table. The harness caps the container at two CPUs, sets the four requested thread variables to two and disables networking. Every run uses automatic container removal with a cleanup trap. Only the task-specific temporary build was used. The private `r1-results/` directory contains reward files, check details, timings, stdout hashes and all group metrics. Pre-freeze pilots are separate in `r1-pilots/`. The blind handoff contains only public files and their hashes.

All 32,000 scored input blocks and both boundary batches also passed an independent input bounds audit. The public manifest was checked against the task and the scalar engine and original graph prefix against the pinned component. See `format-r1.log`, `handoff-r1.py` and `audit.py`.

A clean staged build excludes extra workspace sources and prebuilt artifacts. Runtime isolation here is the standard offline Docker setup with resource limits. This does not establish isolation against arbitrary hostile native code. Task restrictions on file access and the implementation boundary remain part of the contract. No accelerator, downloads or external datasets are required.
