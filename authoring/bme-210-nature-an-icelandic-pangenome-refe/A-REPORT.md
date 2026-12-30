# Role A verification for Round 2

Task `bme-210-nature-an-icelandic-pangenome-refe` · T05_CSB · compbio-gpu · CPU-only Linux ARM64

## Scope and source

Read the full prior B report. Its repair kept ordered switching and indel-sensitive homologous regions. The archived solver already handled those, including uncertainty in the family genotype. The material change here is loss of independence between barcodes even **conditional on the entire genotype**.

Each pulse spends a physical copy from a single cell, even if the new copy never emits. A collision begins on the preceding terminal molecule and can propagate that same molecule over several interleaved pulses. Later draws depend on which physical copies were removed. A child train constrains the transmitted copies in both parents. Observations of known fresh draws give a per-column lower bound on predicted dosage, with equality in completely washed trains. The six losses include terminal depletion and high-collision junctions. The verifier measures the inventory residual separately so a violation does not hide the numerical performance.

The assay and its numerical laws are synthetic benchmark extensions. See PROVENANCE.md for the paper, upstream paths and scope. Rechecked upstream HEAD `37bf07b5675af4b469924e23b11cc2018967fb9b`. The existing ABI, C++ driver, native sketch kernel, reverse complement, Phred and log normalization are preserved. The two-family coverage sample in r2/audit.log exercised 24,596 sketch updates, 354 cache initializations, 168 reverse complements and 18,500 Phred conversions. No patient data or download was used.

## Reference and independent check

The sequence stage uses the nominated diagonals and their one-base shifts, Phred mismatch and insertion weights, a Gaussian span weight and start multiplicity. It approximates span normalization and missing placements. The family stage adds a small evidence floor and sums latent trajectories given a genotype. A pulse supplies terminal-specific likelihoods for the two template identities. A train carries the spent subset and terminal physical copy. The trio uses unordered diploid likelihoods joined through ordered transmitted labels. The backward calculation distributes mass to individual reads. Genotype contributions below 1e-14 posterior mass can be skipped in the origin pass.

An independent direct enumeration in r2/audit.cpp checks the family stage with the same evidence floor over 256 ordered trios, physical permutations and all wash, stay and switch outcomes, including homozygotes and locked links. Across 497,664 member trajectories the maximum marginal difference was 1.89e-15. This check isolates family inference from anchor uncertainty.

## Frozen Docker evaluation

All final runs used the task image built under the requested r2 tag, disabled networking, 4 GiB, two CPUs, four thread caps of two, automatic removal and an exit cleanup trap. The full task file manifest appears in r2/frozen.sha256. The entrypoint was tests/test.sh with the candidate or solution installed before clean staging. The starter and solved public checks use only the same three-fragment interface fixture.

Each scored run covers 6 × 6,000 families. Regimes 0 and 1 use two loci of different diversity, 2 and 3 use three loci with differing noise and gene conversion, 4 mixes three and four loci with balanced biallelic paths, and 5 uses six paths per locus with strong allele sharing. Scoring pools observation numerators and counts. Pooled rows are independent gates. The seven unscored boundary families check 394 rows and 229 locks. Repeated, prefixed and sandwiched probes use the public 1e-12 tolerance.

The two pre-freeze cohorts in cal6000.json and fresh_cal6000.json measured losses against the obsolete table, so their reward fields are not final scores. The second calibration mask was 0x71ad19. freeze.py divided each two-cohort mean by 0.805 and rounded to four decimals. The validation mask `0x569ccba8` was drawn after the freeze. The only validation change in the disposable test copy was the XOR on each regime seed. Four fresh containers gave matching metrics within each seed set at reported precision.

| Run | Reward | Checks | Elapsed s | Slowest mapper s | Headroom range |
|---|---:|---:|---:|---:|---:|
| dev | 1.0 | 72/72 | 52.456 | 21.209 | 17.94–21.35% |
| dev_repeat | 1.0 | 72/72 | 56.450 | 17.181 | 17.94–21.35% |
| fresh | 1.0 | 72/72 | 45.120 | 12.502 | 16.48–22.36% |
| fresh_repeat | 1.0 | 72/72 | 49.534 | 12.461 | 16.48–22.36% |

The worst overall factor is 10.27× using the 580 s internal cap. The worst regime factor is 7.07× using the 150 s mapper limit. All 84 development and validation cells are within 16.48–22.36% using 100 × (1 − error / ceiling).

### Headroom by scope

Each pair is development / held-out, in percent. The corresponding absolute errors, limits, inventory residuals, row counts and individual timings are in r2/dev.json and r2/fresh.json.

| Scope | Location | Path | Exhaustion | Junction | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|
| regime_0 | 18.64 / 20.04 | 18.49 / 19.70 | 18.59 / 19.15 | 17.94 / 20.06 | 20.36 / 22.36 | 18.56 / 20.72 |
| regime_1 | 20.81 / 18.67 | 20.52 / 19.71 | 20.56 / 18.87 | 20.89 / 17.36 | 20.50 / 19.50 | 20.30 / 19.59 |
| regime_2 | 21.35 / 17.54 | 21.10 / 17.29 | 21.05 / 19.20 | 20.86 / 16.78 | 20.28 / 20.87 | 20.91 / 20.49 |
| regime_3 | 21.08 / 18.00 | 20.89 / 17.67 | 21.02 / 20.80 | 20.61 / 16.48 | 21.24 / 18.72 | 20.96 / 20.08 |
| regime_4 | 19.27 / 19.02 | 19.35 / 19.08 | 19.19 / 20.06 | 18.81 / 20.27 | 20.09 / 21.21 | 19.55 / 19.15 |
| regime_5 | 18.72 / 21.75 | 18.81 / 20.70 | 18.81 / 19.29 | 19.07 / 21.42 | 20.34 / 20.85 | 18.95 / 19.97 |
| pooled | 20.14 / 18.92 | 20.05 / 18.73 | 19.95 / 19.66 | 19.88 / 18.42 | 20.51 / 20.48 | 20.02 / 19.98 |

## Adversarial controls

The archived source sizes agree with trial 4wGW5HL. Replaying the recovered files under the archived tests scored 1.0 on 66/66. The exact same files passed Round 2 source integration and ran all six regimes. They missed every accuracy limit independently of the inventory and stress failures.

| Run | Reward | Checks passed | Regimes missing accuracy | Pooled axes missed | Seconds |
|---|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 23/72 | 6 | 6 | 51.236 |
| strong_competent_baseline | 0.0 | 30/72 | 6 | 6 | 47.499 |
| decoupled_or_static | 0.0 | 28/72 | 6 | 5 | 47.984 |
| standalone_bypass | 0.0 | 11/13 | — | — | 0.002 |
| nop | 0.0 | 11/13 | — | — | 0.001 |
| ungapped | 0.0 | 42/72 | 6 | 4 | 56.712 |

| Run | Location | Path | Exhaustion | Junction | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|
| dev | 0.09862 | 0.16829 | 0.31621 | 0.15216 | 0.19261 | 0.28551 |
| fresh | 0.10013 | 0.17106 | 0.31735 | 0.15492 | 0.19267 | 0.28567 |
| r1_winner | 0.21302 | 0.39083 | 0.95481 | 0.55806 | 0.32592 | 0.53052 |
| strong_competent_baseline | 0.22852 | 0.71494 | 1.35559 | 1.17493 | 0.36091 | 0.57795 |
| decoupled_or_static | 0.14090 | 0.24784 | 0.94791 | 0.18891 | 0.27977 | 0.45064 |
| ungapped | 0.12579 | 0.27346 | 0.60361 | 0.22607 | 0.23001 | 0.35656 |

* The strong baseline keeps finite depletion, sequence likelihoods, ordered switches and full trio coupling. It approximates the next retained molecule by the latest fresh draw. It passed all physical and integration checks and failed on accuracy alone.
* The static-reservoir baseline keeps terminal carry and full family inference but resamples from undepleted dosage. It can reuse a spent template.
* The standalone control builds and smoke-tests a working oracle binary in a separate source tree. Source staging properly ignores it. The nop runs smoke on the untouched starter. Both fail at the two required source changes.
* The extra ungapped control retains the serial resolver and the Gaussian and start weighting. It sets the sequence model's instrument gap rate to zero.
* All receipts are in r2 under the run names. r2/controls.py regenerates the two inference controls. r2/replay.sh rechecks the archive. r2/run.sh accepts run names and needs FRESH_SEED for validation runs. r2/audit.sh runs the enumeration and coverage sample. Rebuild the tagged image from the task environment before replay. The earlier B and C reports describe Round 1.

## Handoff

The contract and grader agree on all 42 ceilings. The 20-file PUBLIC-HANDOFF manifest covers the entire public build, instructions and metadata. r2/handoff.py checks fixed source bytes, prefixes, starter hashes, table values and anonymity. Role B should independently verify the serial transition, copy conservation, solver discrimination and resource margins on this round.
