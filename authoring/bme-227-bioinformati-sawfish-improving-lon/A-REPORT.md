# Role A Round 2 verification

Task `bme-227-bioinformati-sawfish-improving-lon` is a single CPU-only T05_CSB extension in the compbio-gpu ARM64 image. The Round 1 Role B report was read in full before editing. B-REPORT, B-STATUS and the C records still describe the prior round. The previous Role A handoff and controls are preserved in r1-backup. The archived task remains intact.

## Systems change

The graph, global alignment and both graph methods remain in the execution path. Every junction observation is inserted and aligned. The full upstream graph.cpp precedes the marker with one extra newline. The pinned checkout, operator crosswalk and component license are recorded in PROVENANCE.md. The supplied cohorts are simulations, with no claim of clinical validation.

A fixed transmitted allele can disappear from much of child 2's tissue even though it remains germline. A single terminal tract has a retained parent and a growth course shared across three visits. The same event alters depth in two phase bins, the distribution of whole molecules spanning the left boundary, singleton origins on split reads and endpoint tags. The same inherited paths determine retained-allele dosage across these observations. Multiplicities sum to two. Cumulative probabilities of a tract cannot retreat along the chromosome. Signed alternate changes consume both tract mass and the proband's germline heterozygote mass.

The driver preserves both extension signatures. A zero-initialized mosaic field represents a valid no-clone prediction. The 17,626-byte graph prefix and eight build inputs are checked. The direct method probes, contract and two-thread execution budgets are aligned. This is retrospective inference with a resource bound. There is no claim of online causality. The public fixture is one three-site shape check. The public handoff contains only scope and the 16 public file digests.

## Round 1 replay

The recorded heredoc and five subsequent edits from trial FWRx6BD reproduce `a-controls/r1_winner/src/graph.cpp` with SHA-256 `0b64da9ca3e318d9b5ec006a565dce0d63137c498445212239f2b46250ff4d83`. The private replay script operates on the clean archive. `check-recovery-r2` checks byte equality and compares all 20 logged scores to the original Harbor trial. The archived Docker replay earned 1.0 on 32/32 checks. The identical source compiled against Round 2, passed the 12 nonscoring checks and failed every pooled loss including all four inherited axes. See recovery-r2.log and r2-results/recovery.

## Verification and controls

The private verifier adapts the previous C++ simulator, evaluator and Python runner. The scored pass uses 5,000 blocks per acquisition group in shuffled order. G1 stresses deletion dropout, G2 splits and label switching, G3 clipped noisy junctions, G4 unequal family coverage and leakage. All groups include both courses and the no-clone possibility. The 24 replay blocks cover assay and size boundaries. The two new losses score joint course and retained-parent uncertainty along the tract and changes in alternate junction fraction over three visits. The pooled ceilings are tighter than the mean group ceilings. Every limit binds independently for acceptance.

| Implementation | Reward | Checks passed | Groups failed | GErr | GBrier | Path | Cis | Tract | Shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 13/42 | 4/4 | 0.11093272 | 0.15850415 | 0.06496570 | 0.04305573 | 0.90298213 | 0.02724898 |
| strong_competent_baseline | 0.0 | 36/42 | 4/4 | 0.08546514 | 0.12284652 | 0.04905921 | 0.03071642 | 0.26064445 | 0.00857430 |
| decoupled_or_static | 0.0 | 12/42 | 4/4 | 0.28520376 | 0.39379454 | 0.18784275 | 0.25000000 | 0.90298213 | 0.02724898 |
| standalone_bypass | 0.0 | 9/42 | 4/4 | 0.68517343 | 0.64067043 | 0.45084386 | 0.25000000 | 0.90298213 | 0.02724898 |
| nop | 0.0 | 9/42 | 4/4 | 0.68517343 | 0.64067043 | 0.45084386 | 0.25000000 | 0.90298213 | 0.02724898 |
| local_phase | 0.0 | 26/42 | 4/4 | 0.10438097 | 0.14624205 | 0.06748885 | 0.05823100 | 0.21630705 | 0.00844352 |
| development | 1.0 | 42/42 | 0/4 | 0.08470538 | 0.12079142 | 0.04864025 | 0.02800945 | 0.17702780 | 0.00710446 |
| validation | 1.0 | 42/42 | 0/4 | 0.08391343 | 0.11941807 | 0.04843405 | 0.02814965 | 0.17596897 | 0.00692881 |

The strong baseline uses the joint three-visit inference engine, selects the modal whole tract including the null possibility and conditions all predictions on that segmentation. The local-phase control integrates over a shared label at each site across visits and resets it between sites. The decoupled model integrates transmission and founder genotypes using independent site evidence and assumes no clone. The standalone control installs an independent executable and exercises it on smoke input. Clean rebuilding ignores it, yielding the exact nop output digest. Nop leaves both starter methods untouched.

| Control | G1 failed axes | G2 failed axes | G3 failed axes | G4 failed axes |
|---|---|---|---|---|
| r1_winner | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GBrier, Path, Cis, Tract, Shift |
| strong_competent_baseline | Tract, Shift | Tract | Tract | Tract |
| decoupled_or_static | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift |
| standalone_bypass | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift |
| nop | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift | GErr, GBrier, Path, Cis, Tract, Shift |
| local_phase | Path, Cis | Path, Cis, Tract | GErr, GBrier, Path, Cis, Tract, Shift | Path, Cis |

## Oracle and calibration

The private oracle marginalizes local sequence errors and physical cell sources. A sparse forward pass retains up to 320 founder-history rows with all 16 phase configurations inside each row. Older tract starts merge after three sites. It draws 512 deterministic backward samples and uses them jointly for probabilities and path decisions. Pruning and finite sampling make this an approximation. The unpruned three-site terminal law matched a separate enumeration over founder triples, source assignments, all transmissions, clone hypotheses and phase paths to L1 error 1.65e-14. See check-r2 and audit-dp-r2.log. The independent scoring fixture reproduced a perfect family, analytically computed null-tract losses and six invalid-output rejections. See check-scoring-r2 and score-r2.log.

Calibration used 806475193 and 475639977. The first holdout, 148630536, passed but reached 24.18% on G3 Shift. It was reclassified as calibration. The final limits use all three means divided by 0.82 pooled or 0.805 per group, rounded to six decimals. `freeze-r2.py` and `frozen-r2.sha256` record this lock. Only afterward was the separate validation seed 341251968 drawn. The final validation changed the scored and boundary seeds only. Earlier provisional logs are retained for audit. No oracle changes were made between calibration and validation.

The entries below give loss and percent headroom, computed as 100 times (limit minus loss) divided by limit. The score comparisons use unrounded binary64. All 30 checks on both final seeds fall within 17.81% to 23.56%.

| Seed and cohort | GErr | GBrier | Path | Cis | Tract | Shift |
|---|---:|---:|---:|---:|---:|---:|
| development pooled | 0.08470538 (18.42%) | 0.12079142 (18.11%) | 0.04864025 (18.64%) | 0.02800945 (18.77%) | 0.17702780 (18.54%) | 0.00710446 (18.09%) |
| development g1 | 0.09793789 (19.23%) | 0.13848354 (19.22%) | 0.05531920 (19.60%) | 0.02988785 (19.17%) | 0.24459901 (18.13%) | 0.00843431 (19.68%) |
| development g2 | 0.07024711 (19.89%) | 0.10101192 (19.93%) | 0.04152048 (19.91%) | 0.02679564 (19.84%) | 0.14459775 (19.54%) | 0.00603376 (19.42%) |
| development g3 | 0.08549064 (20.49%) | 0.12284773 (20.10%) | 0.04631550 (20.84%) | 0.02009032 (20.70%) | 0.10177073 (20.97%) | 0.00579344 (17.81%) |
| development g4 | 0.08512325 (20.11%) | 0.12079117 (19.30%) | 0.05139364 (20.24%) | 0.03516242 (21.41%) | 0.21713017 (21.96%) | 0.00815465 (20.86%) |
| validation pooled | 0.08391343 (19.18%) | 0.11941807 (19.05%) | 0.04843405 (18.99%) | 0.02814965 (18.36%) | 0.17596897 (19.03%) | 0.00692881 (20.12%) |
| validation g1 | 0.09536875 (21.35%) | 0.13548215 (20.97%) | 0.05425937 (21.14%) | 0.02992316 (19.07%) | 0.23772940 (20.43%) | 0.00828753 (21.08%) |
| validation g2 | 0.06900436 (21.31%) | 0.09906871 (21.47%) | 0.04081569 (21.27%) | 0.02655094 (20.57%) | 0.14086871 (21.62%) | 0.00572400 (23.56%) |
| validation g3 | 0.08754474 (18.58%) | 0.12420860 (19.22%) | 0.04780563 (18.29%) | 0.02065642 (18.47%) | 0.10214201 (20.68%) | 0.00560682 (20.46%) |
| validation g4 | 0.08369799 (21.45%) | 0.11886199 (20.59%) | 0.05085080 (21.08%) | 0.03550859 (20.64%) | 0.22352571 (19.66%) | 0.00810327 (21.36%) |

## Docker replay evidence

| Run | Checks | Caller seconds | Docker wall seconds | Full scored output SHA-256 |
|---|---:|---:|---:|---|
| development | 42/42 | 43.031 | 58.100 | `2504490395483641fa103da08839ec3e632608a764454ecb8f2a46bbd6a6c45d` |
| development-repeat | 42/42 | 43.718 | 65.296 | `2504490395483641fa103da08839ec3e632608a764454ecb8f2a46bbd6a6c45d` |
| validation | 42/42 | 44.179 | 63.138 | `cb1cf7e37a76cf332a67517639216d7b4f6ef1a06bae33ba63dfb2ad63e5c113` |
| validation-repeat | 42/42 | 47.542 | 69.401 | `cb1cf7e37a76cf332a67517639216d7b4f6ef1a06bae33ba63dfb2ad63e5c113` |

Worst caller time was 47.542 s against 300 s (6.31×). Worst Docker wall time including installation, compilation, probes and scoring was 69.401 s against 600 s (8.65×). The verification runs used the required image tag, --rm, two CPUs, four thread caps set to two, network isolation and cleanup traps. The temporary task tag was removed after verification. The upstream base remains available.

Reproduce with `./run-r2 build`, `./run-r2 oracle development`, `./run-r2 oracle validation 341251968` and `./controls-r2`. Run the private checks with `./check-r2`, `./check-scoring-r2` and `./check-recovery-r2`. Every final result is under r2-results using its row name. The final audited tree is frozen in frozen-r2.sha256. Remove the temporary image after the runs. Role B can work independently from PUBLIC-HANDOFF.md, instruction.md, task.toml and environment only.
