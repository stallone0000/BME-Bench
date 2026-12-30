# Role A verification, Round 1

Ready for independent verification on linux/arm64. The archived winner reproduced all 48 Round 0 scores and earned 1.0 there. With the same two source files it earns 0.0 on Round 1. All five negative controls earned 0.0. The two development runs and two independent-seed runs each passed 12/12 at reward 1.0.

## What changed

The single compression decision now covers four full-bank training checkpoints on the real recurrent encoder, autoregressive decoder and conditional domain classifier. The reference takes three pairs of Adam steps in order, updating the critic first and then differentiating through both inputs to the updated critic in the joint mortality and reconstruction step. It preserves the two optimizer histories. Source emphasis rotates by neighbor rank. Only the original one-event and three-survivor support per condition can be reused. Each epoch separately conserves each outcome fraction and obeys the box. Momentum error and accumulated update error both carry over. An error corrected later still counts at the earlier epoch.

The teacher is the full bank throughout. Scoring measures a replay approximation along that path. It does not simulate an independently trained student, impose an online information embargo or estimate clinical efficacy. This is a new storage-constrained engineering task. See PROVENANCE.md for upstream mapping and license notes. Intact model, sampler, utility and license files match the pinned checkout. The private generator supplies synthetic vectors and stays directly. It uses neither fitted patient weights nor actual hospital records.

The development generator uses admissions seed 730901 + 101i and model seed 54321 + 73i. Both formulas get the fresh offset 510603671 in validation. The twelve cases span early and late disturbances in perfusion, desaturation, renal change, fever, sensor drift and monitor gaps. Each has 16 sources of 40–48 stays. The smoke exercises the small two-source interface only. The case ceiling applies independently to every disturbance, including both variants of each family.

## Mechanical checks

The shell checks the twelve locked digests. The worker resolves the private bank by absolute sibling path in isolated Python. It checks direct bases, method interfaces, source order, response arrays, state, support persistence, boxes and stratum sums. It computes all reference checkpoints independently of the candidate, passing the candidate separate tensors. Candidate and grader share an interpreter. Ordinary mistakes and bypasses are checked, with no security sandbox claim. Process-group RSS sampling can miss brief peaks.

The solution models the full reference schedule with copied networks, normalizes response rows within strata and factors the temporal objective. It ranks common support changes with four separate ridge projections, then screens simultaneous four-column changes in the full temporal metric. It solves bounded survivor allocations on each promising support and balances the four losses through a simplex dual. It stops early on a sufficiently good feasible design. No case identifiers, private data, constants for individual cohorts or test files enter the solution.

The original 24-prefix audit and the accelerated reference agreed exactly on 4 cases × 4 checkpoints × 4 blocks. The independently implemented solution path differed by at most 2.23e−16. A separate filter calculation agreed to 2.23e−16. Negative entries, support churn, box violations and changed outcome mass were each rejected. See runs/r1/final-crosschecks.log.

## Numerical gates

Headroom is 100 × (1 − observed / ceiling). The individual row uses the maximum of the 12 independently bounded case values. All eight limits on both suites are inside the requested band. The oracle used at most 71.214 s for the full verifier, giving 7.93× against the 565 s worker cutoff and 8.43× against the overall 600 s budget. Highest sampled oracle RSS was 774.27 MiB.

| Measure | Ceiling | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| forecast RMS | 0.081 | 0.06448370 | 20.39% | 0.06693008 | 17.37% |
| mortality RMS | 0.14175 | 0.11583735 | 18.28% | 0.11712842 | 17.37% |
| calibration RMS | 0.081 | 0.06519918 | 19.51% | 0.06693169 | 17.37% |
| domain RMS | 0.10935 | 0.08938847 | 18.25% | 0.09034993 | 17.38% |
| forecast max | 0.108 | 0.08335604 | 22.82% | 0.08837869 | 18.17% |
| mortality max | 0.189 | 0.14587804 | 22.82% | 0.15466040 | 18.17% |
| calibration max | 0.108 | 0.08335695 | 22.82% | 0.08838099 | 18.17% |
| domain max | 0.1458 | 0.11253015 | 22.82% | 0.11931142 | 18.17% |

## Gate results

| Run | Reward | Cases passed | Seconds | Sampled peak MiB | Failed families |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 12/12 | 42.380 | 774.3 | 0 |
| oracle_repeat | 1.0 | 12/12 | 71.214 | 774.0 | 0 |
| oracle_val | 1.0 | 12/12 | 22.882 | 774.3 | 0 |
| oracle_val_repeat | 1.0 | 12/12 | 39.538 | 774.0 | 0 |
| r0_winner | 0.0 | 0/12 | 120.241 | 996.4 | 6 |
| strong_competent_baseline | 0.0 | 0/12 | 43.243 | 722.2 | 6 |
| decoupled_or_static | 0.0 | 10/12 | 47.169 | 773.5 | 2 |
| standalone_bypass | 0.0 | 0/12 | 18.569 | 682.0 | interface |
| nop | 0.0 | 0/12 | 14.311 | 681.9 | interface |

| Numerical control | Forecast RMS | Mortality RMS | Calibration RMS | Domain RMS | Violations by axis in order |
|---|---:|---:|---:|---:|---|
| r0_winner | 0.5927307 | 0.7726827 | 1.6127814 | 1.3957828 | 12, 12, 12, 12 |
| strong_competent_baseline | 0.1858571 | 0.3252484 | 0.1858558 | 0.2509069 | 12, 12, 12, 12 |
| decoupled_or_static | 0.0893706 | 0.1539768 | 0.0794780 | 0.1202578 | 2, 2, 1, 2 |

* The unchanged winner accepts the tuple-compatible bank. Its constant plan is legal and goes through every numerical check. The failure is measured loss of fidelity. Source hashes and recovery steps are in a-controls/r0_winner. The archived and reconstructed result files are equal after removing peak RSS.
* The competent control uses the same teacher, four responses, temporal metric, constrained refit and final minimax solver. It runs twelve deterministic starts, alternating exact fixed-weight within-stratum exchanges and joint bounded weight updates for up to ten sweeps. It polishes the best four supports. It cannot anticipate how moving a stay changes the available continuous weight directions during the exchange.
* The decoupled control uses the full teacher and shared-support search but minimizes the four instantaneous errors independently of their history by using a diagonal temporal metric.
* The standalone pair passes its own smoke, leaving the required entry points unimplemented. The no-op leaves the starter unchanged. Both fail at the required interface.

## Calibration history and reproduction

Early experiments remain under calibration/r1. A first preliminary suite passed with excessive margins. The next trial exposed a difficult renal cohort and failed its individual limits. Both were retired to calibration. A diagnostic rerun of the final implementation on these two development experiments also passed, including the earlier renal failure. These easier, previously seen samples are outside the two frozen gates. Their largest margin was 29.56% (see calibration/r1/recheck-*/results.json). The published limits were kept fixed across fresh validation and all repeat runs. The revised search evaluates more projected exchanges, uses different relative block scales and refits joint weights after each support search. The final independent seed was drawn after the search and numerical ceilings were fixed. The validation bank differs only in SEED_OFFSET. This evidence covers the named suites, without a guarantee on arbitrary other seeds or solver attempts.

The complete task digests and validation file digest are in runs/r1/freeze.json. The two oracle runs on each suite agree exactly after removing peak RSS. runs/r1/audit.json is computed by verify_round.py from actual gate results. The test and solution are offline. Docker uses the required ARM64 neuro-signal image with two CPUs, 3 GiB memory and swap limit, no GPU, no network, ephemeral containers and read-only input mounts. The verifier runs through test.sh. No new Harbor solver job was used.

From the benchmark root, use the saved validation directory and these commands. Generating another seed would change the experiment.

```bash
id=bme-127-npjdigitalme-bridging-data-gaps-of
a=authoring/$id
docker build -t bmebench-a-$id:r1 tasks/$id/environment
bash "$a/gate.sh" oracle oracle_repeat oracle_val oracle_val_repeat
bash "$a/gate.sh" r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
python3 -B "$a/verify_round.py"
docker rmi -f bmebench-a-$id:r1 || true
```
