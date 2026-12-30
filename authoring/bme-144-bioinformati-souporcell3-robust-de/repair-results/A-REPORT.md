# Round 1 Role A verification

**Scope.** `bme-144-bioinformati-souporcell3-robust-de` remains one integrated donor demultiplexing task in T05_CSB, compbio-gpu, linux/arm64. The CPU path uses the pinned Rust projection. The B and C reports in this directory cover the archived version. The original Role A record and verification replay are in `r0/`. The task archive in easy-pool was left intact.

## What changed

The assay starts after UMI counting and variant selection. Discovery retains both original Python and compiled boundaries, including sparse allele observations, three annealed passes, reliability, limited locks, and the fixed one-to-one mapping. The projection and its independent trusted copy are byte-identical to the archived version. The upstream checkout is at `97fbf4de5d2308a8eae0adf3e976ab7d8c8e52b6`. See `PROVENANCE.md` for the source crosswalk, license record and the boundary between upstream code and synthetic extensions.

Four panel advances replace the second capture. Each loses half the previous loci and all raw droplets. Every new block starts with zero inherited counts. Only singlet probability mass can transfer that block to the next call. Retained totals discount correlated reads by their effective sample size. An erroneous pair call discards evidence and an erroneous singlet can transfer a mixture into the next donor panel. A single discovery permutation scores all later calls. The verifier materializes the next batch only after validating, scoring and reducing the present batch. The worker uses a new process and directory at every call. This enforces causal inputs within the contract. The process boundary assumes contract-compliant access to files and system resources.

Heterozygous expression now depends on a latent state shared across loci in each cell. Doublets have two independent states, unequal transcript shares and unknown orientation. The generator preserves each pedigree's donor ordering over all six blocks, with independent segregation per locus. Six settings cover abundance skew, sibships, high doublet load, modular expression, ambient RNA with heavy read repetition, and combined stress. Each has three independent experiments. This is synthetic systems evaluation. No clinical efficacy claim is implied.

Five axes separately constrain dosage accuracy, exact singlet probability, doublet escape into singlet calls, exact pair log loss and top pair identity. Both class-specific errors matter because blanket suppression of singlet or pair probability distorts the retained counts. Each lane is scored on its own commit. Errors are averaged across lanes, then experiments. The grade requires all 30 regime ceilings, five pooled ceilings, and per-experiment discovery floors, along with isolation, deterministic probes, integrity and resource checks. There is no per-lane threshold. The public smoke only checks valid array handoffs on tiny arbitrary counts.

## Reference and self-adversarial checks

The reference retains the discovery repair described in `r0/A-REPORT.md`. The new readout initializes diploid uncertainty from inherited counts, models the two cell states throughout a droplet, and updates genotype evidence from weighted singlet assignments. For a droplet's leading donor it subtracts that droplet's own log evidence before scoring. It sums the two expression states of each contributor and both orientations, pruning unlikely major donors. This is approximate inference. In particular the compressed panel does not identify which states produced its inherited counts. The reference uses neither hidden parameters nor generator seeds.

* **Original winner.** `recover.py` extracted the 26 module editing commands from the archived ATIF trajectory. The `replay-check` script verifies the intermediate byte counts recorded at step 105 and checks that the edits in `r0/replay/` reproduce the two files in `a-controls/r0_winner/`. The archived task rerun earned 1.0 on 22/22 checks. Every reported biological metric across all 12 experiments exactly matched the winning trial, excluding time. The Round 1 run used those same files without a signature adapter. Its discovery and readout calls remained valid.
* **Upgraded baseline.** The same discovery, state-aware likelihoods, diploid posterior updates, candidate enumeration, transfer and a further round of joint fitting are used. It scores droplets under the posterior fitted using their own reads. It performs well on singlets and dosage, but its doublet errors reveal the cost of overconfidence at low yield.
* **Static.** Uses the full discovery and cell-state likelihoods with the inherited panel and population priors held fixed inside each lane.
* **Standalone bypass.** A separate driver computes its own four-pass assignments and runs an actual four-lane analysis outside the required hooks. Its output shapes are recorded. The evaluator loads only the two designated workspace modules, so this driver and the unmodified starter receive identical scores.
* **No-op.** Runs the starter unchanged.

An early high-yield pilot let the fitted-posterior control through. Lower yields leave materially uncertain genotypes and expose self-inclusion effects. Pilot records, including initial float32 range-check failures corrected by bounding reported dosages, are retained under `pilot-r1/runs/`. Those runs are excluded from the evidence below. A separate diagnostic in `r1-results/impulse.log` used the old readout on lane one only, then the reference on the remaining lanes of the first experiment per regime. Mean lane-two dosage RMS rose from 0.16740 to 0.17930 and doublet log loss from 2.08595 to 2.16437 with identical new observations. The reference largely recovered by lane three. The original lane scores remain irrevocable.

A separate identity check (`transfer-test.py`) exchanged two profile indices at the first commit only. In the first experiment of each regime, all subsequent top event calls followed the exchanged indices and the frozen mapping penalized them. Lane-four mean singlet RMS increased from 0.17640 to 0.36258. An initial diagnostic incorrectly assumed that reordering the profiles would also preserve every floating-point output to within a 10⁻⁶ absolute tolerance plus 10⁻⁵ relative tolerance. With the changed input order, the largest differences after undoing the permutation were 9.61e-07 in dosage and 4.97e-06 in probability. The final diagnostic checks the actual label and state mapping and records numerical differences in `r1-results/transfer-test.log`. This diagnostic does not change the grader or its identical-input determinism check.

## Reproducibility

All final runs used `bmebench-a-bme-144-bioinformati-souporcell3-robust-de:r1`, built from `environment/` on the ARM64 base. The exact task tree was frozen in `r1-results/frozen.sha256` before evaluation. The only validation change was adding 73000 to every generator seed in a private copy, distinct from the calibration offsets 0, 10000 and 20000. Each run used Docker with automatic container removal, network disabled, two CPUs, 4 GiB cgroup memory and the 3072 MiB verifier RSS ceiling. The reference was installed via `solution/solve.sh`. The same `tests/test.sh` graded every run. After the runs the Round 1 tag was removed and its absence checked (`r1-results/docker-cleanup.log`).

`run-r1 MODE OUTPUT [OFFSET]` reproduces a run with a fresh output name after building the specified image. MODE is oracle or a directory in `a-controls/`. Raw rewards, per-lane scores, worker timings, digests and test copies are under `r1-results/OUTPUT/`. `validate-assay.py` independently checks all caps, panel continuity, probability transfer, mass conservation, unordered indices and zero error on perfect predictions. `audit.py` checks the task for identifying strings and generates the public hash inventory. `certify.py` checks raw records, replay equivalence, hashes, deterministic repeats and margins, then generates this report and status.

For each suite both full runs agreed exactly on all recorded biological metrics, including all 72 sets of lane values. Error margin is 100 × (1 − observed / cap), computed before display rounding. Discovery floors use 100 × (observed − floor) / observed. Time and memory are operational limits. Repeated runs are not counted as additional independent draws. The validation result concerns fresh seeds from the same six designs.

## Results from the frozen runs

| Run | Reward | Checks passed | Failed regimes | Time (s) | Peak MiB | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | 1.0 | 34/34 | 0 | 111.382 | 426.05 | 0.15651 | 0.18007 | 0.37993 | 1.96517 | 0.46879 |
| `dev-repeat` | 1.0 | 34/34 | 0 | 126.666 | 420.16 | 0.15651 | 0.18007 | 0.37993 | 1.96517 | 0.46879 |
| `validation` | 1.0 | 34/34 | 0 | 106.422 | 423.16 | 0.15652 | 0.17900 | 0.37587 | 1.93837 | 0.46917 |
| `validation-repeat` | 1.0 | 34/34 | 0 | 123.118 | 423.44 | 0.15652 | 0.17900 | 0.37587 | 1.93837 | 0.46917 |
| `r0_winner` | 0.0 | 24/34 | 6 | 376.380 | 462.74 | 0.25121 | 0.72017 | 0.27040 | 8.06859 | 0.77591 |
| `strong_competent_baseline` | 0.0 | 26/34 | 6 | 126.761 | 421.78 | 0.15398 | 0.10462 | 0.56216 | 2.72546 | 0.47489 |
| `decoupled_or_static` | 0.0 | 23/34 | 6 | 131.297 | 423.66 | 0.26125 | 0.41477 | 0.49665 | 3.87018 | 0.81695 |
| `standalone_bypass` | 0.0 | 6/34 | 6 | 35.845 | 371.13 | 0.38675 | 0.99450 | 0.10145 | 5.23142 | 0.99253 |
| `nop` | 0.0 | 6/34 | 6 | 35.855 | 384.84 | 0.38675 | 0.99450 | 0.10145 | 5.23142 | 0.99253 |

### Dev errors and margins

| Regime | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|
| Skew | 0.16084 (19.98%) | 0.18236 (18.95%) | 0.40312 (17.90%) | 2.15604 (17.08%) | 0.51511 (17.58%) |
| Sibships | 0.15269 (20.47%) | 0.17798 (20.19%) | 0.35411 (21.48%) | 1.78048 (21.56%) | 0.44515 (21.21%) |
| Coincidence | 0.15563 (19.78%) | 0.19477 (18.16%) | 0.38914 (20.58%) | 2.03985 (20.63%) | 0.49029 (20.28%) |
| Expression | 0.15449 (19.96%) | 0.17275 (16.95%) | 0.35997 (18.93%) | 1.64349 (19.44%) | 0.38471 (21.49%) |
| Background | 0.15734 (20.13%) | 0.17161 (20.55%) | 0.40592 (18.82%) | 2.03714 (17.19%) | 0.46275 (18.10%) |
| Compound | 0.15808 (20.16%) | 0.18092 (21.34%) | 0.36730 (21.85%) | 2.13401 (19.77%) | 0.51472 (19.58%) |
| pooled | 0.15651 (18.91%) | 0.18007 (17.78%) | 0.37993 (18.64%) | 1.96517 (17.78%) | 0.46879 (18.47%) |

### Validation errors and margins

| Regime | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|
| Skew | 0.16077 (20.01%) | 0.17668 (21.48%) | 0.39947 (18.64%) | 2.03167 (21.86%) | 0.48073 (23.08%) |
| Sibships | 0.15272 (20.46%) | 0.17789 (20.23%) | 0.35798 (20.63%) | 1.86079 (18.03%) | 0.46758 (17.24%) |
| Coincidence | 0.15598 (19.60%) | 0.19487 (18.12%) | 0.38557 (21.31%) | 2.06380 (19.70%) | 0.50455 (17.96%) |
| Expression | 0.15355 (20.44%) | 0.16377 (21.26%) | 0.35272 (20.56%) | 1.61363 (20.90%) | 0.38612 (21.20%) |
| Background | 0.15909 (19.24%) | 0.17724 (17.95%) | 0.39016 (21.97%) | 1.95253 (20.63%) | 0.46405 (17.87%) |
| Compound | 0.15700 (20.71%) | 0.18355 (20.20%) | 0.36928 (21.43%) | 2.10779 (20.76%) | 0.51201 (20.00%) |
| pooled | 0.15652 (18.90%) | 0.17900 (18.26%) | 0.37587 (19.51%) | 1.93837 (18.90%) | 0.46917 (18.40%) |

Minimum discovery recall and ARI on dev were 1.000000 and 1.000000 (margins 20.00% and 17.00%).
Minimum discovery recall and ARI on validation were 0.985294 and 0.998471 (margins 18.81% and 16.87%).

The slowest oracle ran in 126.666 s, giving 4.74× runtime headroom. Error margins ranged from 16.95% to 23.08% across the two suites.

### Upgraded baseline failures

- Skew — escape_rms=0.582933>0.491, doublet_loss=2.956890>2.6
- Sibships — escape_rms=0.530943>0.451, doublet_loss=2.441354>2.27
- Coincidence — escape_rms=0.552958>0.49, doublet_loss=2.659896>2.57
- Expression — escape_rms=0.528647>0.444, doublet_loss=2.276127>2.04
- Background — escape_rms=0.610697>0.5, doublet_loss=2.990077>2.46
- Compound — escape_rms=0.566769>0.47, doublet_loss=3.028424>2.66

### Singlet RMS over successive lanes

| Run | Lane 1 | Lane 2 | Lane 3 | Lane 4 |
|---|---:|---:|---:|---:|
| r0_winner | 0.59015 | 0.75540 | 0.76300 | 0.77213 |
| dev | 0.16732 | 0.19603 | 0.17536 | 0.18155 |

