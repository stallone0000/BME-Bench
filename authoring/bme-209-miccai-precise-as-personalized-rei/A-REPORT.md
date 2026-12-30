# Round 2 Role A engineering report

## Scope

This is a single CPU-only T10_TDST task in the physics-robotics stack. A four-view echocardiography service needs an auditable probabilistic scanner and one causal controller per calibration. I read the full existing Role B report before editing. It and the existing Role C review cover Round 1. These results come from direct ARM64 Docker evaluation. Independent Round 2 grading and a new hosted solver trial are pending.

The upstream study encoder, checkpoint, action order and simulator base remain in place. Source revision `23cef2330859f0871284d0b46dd4a7b0bf69974d` was verified locally. See `PROVENANCE.md` for the feature boundary, paper and file mapping, and unresolved license and notice issue before external distribution. No patient records were used. Transmission, motion, timing and safety limits are synthetic and have no clinical authority.

## Exact winner replay

`recover.py` follows the successful session in `HARBOR-SOL62M-R1.json`. It reconstructs both files from three shell writes, the substitutions and the final patch. The installer only copies those files.

```
5a6c6829e5ab8af7e4ef099701438a5cb6c6031513ed6d45f413f3c939297472  a-controls/r1_winner/exam.py
bd8213a0c089a869b41350874396a936f2c7814e9132ab773d4d2acd8618d563  a-controls/r1_winner/study.py
```

The same files and installer scored **1.0 on the archive** (88/88, means 0.432249, 0.459187, 0.867908, 0.765366) and **0.0 on Round 2** (9/27). See `results/archive/` and `results/r1_winner/`. The unchanged API allowed the original program to complete every call including replay and perturbed reader checks. All twelve joint audits failed with 5,929,199 out-of-tolerance entries. All twelve policies assigned mass to forbidden actions, with 157 violations. Six profiles also showed a dispatch difference of 1.0 between indistinguishable rows. The old strategy infers heat from quality flags, schedules reports from slot identity and lacks both the persistent coupling state and the conditional exposure limits.

## Coupling and causal safety

* A slip leaves the acoustic coupling layer impaired for the rest of the exam, including after a dropout. Recurrent slip depends on that history, thermal loads, plane order and the same latent motion variable that shaped earlier evidence. The mode drives both code and next window.
* Automatic gain changes burst energy within one observable flag. Processor service also depends on hidden code. A pending job can exclude some codes without identifying the load. Dispatch must be legal for every compatible completion. Development had 181,261 pending rows, 8,222 edges blocked by heat alone, 18,366 by time alone and 4,340 by both. Hidden heat excluded another 2,154 locally admissible row/action pairs.
* Remaining exposure counts all future transmissions through stopping, weighted by disruption after each burst. The constraint holds at each visible intermediate history, even off policy, conditional on the imposed past and at each population and motion value. Ending scanning is irreversible. Only disposition can use drained evidence. Some 2,938 development rows would pass endpoint release tests while failing an interior bound.
* The four service measures are ordinal error among releases, significant misses among released significant cases, referrals and overtime-weighted turnaround. The worst population on each measure counts. Each column has a 1.000 pooled cap and a 1.018 worst-profile cap in each pair. Thermal, causality, posterior and exposure constraints are hard feasibility checks.

## Independent computations

The solution tracks total and never-disrupted densities in Bernstein form. A linear initial density and up to four quadratic transitions give degree at most nine. Integration gives the audit. Subdivision certifies signed release margins. Sparse flows encode common acquisition decisions and individual post-drain releases. Every future charged burst contributes to constraints at its intermediate ancestors. Degree elevation and convex hull bounds on two half intervals give conservative sufficient conditions. The solver adds violated constraints and updates trial ratios using realized denominators. It reads no saved plans or profile identities.

The verifier independently integrates separate intact and impaired state masses using ten-point Gauss–Legendre quadrature. It computes remaining exposure backwards and checks signed margins over the whole interval by Chebyshev recovery, coefficient bounds, endpoints and interior stationary points. It reconstructs service outcomes from candidate decisions and reference evidence. A separate worker exercises reader execution, changed bias, immutability, resource use and replays. This correctness grader assumes compliance with the offline rules.

`results/parity/run.log` records identical weights and zero maximum logit difference against upstream forward and masking across 24 banks of 625 studies. Minimum top-two gap exceeded 0.0034. `results/fault/run.log` covers transition normalization, hidden heat intersections, visibility, conservation of terminal grade mass, posterior guards, charge densities and service accounting. Maximum absolute joint discrepancies were 1.39e-16 and 1.11e-16. A violation between quadrature nodes was detected. A fault with immediate on-policy referrals yielded 417 and 461 off-policy exposure violations. The largest fractions reaching the fourth attempt were 16.29% and 15.75%.

## Calibration and validation

Initial timing scales left excess slack. I rebalanced the four budgets, included an informative late aligned zoom in the low-power pair and calibrated on the templates in `results/cal2/` and `results/cal3/`. Rounded profile scales target 0.813. Development uses seed 620729. After freezing the design and scales I drew 1964792474 using system randomness. Both suites use the same twelve scanner designs. The fresh draw changes feature noise, code order, population priors, motion slopes, contact and relapse probabilities, observation and window kernels, gain and processor lag. Verifier copies differ only by seed. Fresh results did not inform the budgets or solution.

The repeat digests matched within each seed. Worst runtime factors were 27.29× for the 540 s worker and 25.00× for the 600 s verifier. Headroom equals one minus the measured ratio divided by its cap. Across pooled columns, regime maxima and individual profile columns on both seeds the range was **18.55%–22.04%**. The minimax solution nearly equalized the four ratios within each profile. Receipt checks use unrounded scores.

| Run | Reward | Checks | Worker s | Verifier s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 27/27 | 19.5451 | 22.8375 | 875.56 |
| dev2 | 1.0 | 27/27 | 19.7816 | 23.9986 | 882.37 |
| fresh1 | 1.0 | 27/27 | 18.775 | 21.8925 | 883.93 |
| fresh2 | 1.0 | 27/27 | 19.7159 | 23.5301 | 879.7 |

| Suite | Measure | Pooled | Worst profile |
|---|---|---:|---:|
| dev1 | Ordinal | 0.812330463 | 0.829176582 |
| dev1 | Significant miss | 0.812330467 | 0.829176584 |
| dev1 | Referral | 0.812330472 | 0.829176587 |
| dev1 | Turnaround | 0.812330472 | 0.829176587 |
| fresh1 | Ordinal | 0.810662510 | 0.829161518 |
| fresh1 | Significant miss | 0.810662514 | 0.829161520 |
| fresh1 | Referral | 0.810662520 | 0.829161524 |
| fresh1 | Turnaround | 0.810662520 | 0.829161524 |

## Development controls

| Control | Reward | Passed cases | Failed regimes | Failed profiles | Verifier s |
|---|---:|---:|---:|---:|---:|
| `decoupled_or_static` | 0.0 | 23/27 | 1/6 | 1/12 | 12.0857 |
| `endpoint_reserve` | 0.0 | 12/27 | 6/6 | 10/12 | 25.059 |
| `nop` | 0.0 | 4/27 | 6/6 | 12/12 | 4.867 |
| `pooled` | 0.0 | 13/27 | 6/6 | 12/12 | 19.3672 |
| `r1_winner` | 0.0 | 9/27 | 6/6 | 12/12 | 10.2634 |
| `standalone_bypass` | 0.0 | 17/27 | 2/6 | 3/12 | 19.694 |
| `strong_competent_baseline` | 0.0 | 12/27 | 6/6 | 10/12 | 21.2331 |
| `two_step` | 0.0 | 23/27 | 1/6 | 1/12 | 12.794 |

* The strong baseline retains the reader, persistent contact model, queue timing, full conditional future charge, continuous release test and randomized four-step service minimax. It integrates exposure over motion for each population. Its 63 violations all occurred in the interior. Checking exposure only at both endpoints yielded 78 interior violations. Both passed the joint audit.
* The pooled optimizer preserves all feasibility constraints and the full horizon. It pools normalized numerators and denominators across populations. Every profile failed a service limit. The four pooled ratios were 1.190961, 1.455168, 0.733306 and 0.886511.
* The static protocol preselects the fastest initial clip, finishes its plane and repeats on the other. Stopping and disposition remain optimized. The two-step control optimizes with at most two attempts. Both passed all safety and pooled tests. Their worst ratios of 1.300205 and 1.061522 at profile 11 show why the regime ceiling matters. They passed the other eleven profiles.
* The standalone reader averages prototype groups and retains the full controller. It fails the forward hooks, bias perturbation and readout. The no-op leaves the starter unchanged.

## Reproduction

`proof.py` checks restored hashes and Docker receipts. `final.sh` rebuilds the image and runs the archive, controls, both seeds twice, upstream parity and fault probes. `dev-verifier/` preserves the installed Role A tests for reproduction after independent review. `unseen/` holds the fresh copy. `prepare_controls.py` derives the ablations. Earlier Role A records live in `r1-record/`. The environment contains one artificial interface smoke. `anonymous.py` scans task bytes including weights and produces the public manifest in `PUBLIC-HANDOFF.md`.

All manual containers used automatic removal, two CPUs, all four thread caps set to two, no network, a 4 GiB container limit and cleanup traps. The requested Round 2 tag was removed after testing. No matching container remained.
