# Round 1 engineering report

## Result and scope

The recovered winner scored 1.0 on the archived verifier and 0.0 here. The wrapper and both editable APIs are unchanged. The original event solver still computes the correct uncompressed responses. The change is in how the service uses the compressed operator, including its effects on variation generated in earlier intervals.

The unchanged sparse kernel implements drift, migration, mutation and finite-sample closure. Each reuse consumes the result of the preceding pulse, including transported branch length and its four log sensitivities. The same two frames are reused at all six horizons. A transient approximation can change the input to every later event. The cache must also preserve the surviving segregating mass for every input cell in all five channels. This is an offline, deterministic population-genetics computation on synthetic histories. See PROVENANCE.md for the source correspondence and the distinction between the fixed-grid pulse model and the upstream lineage-expanding event.

## Recovered trial and controls

The original trial is recorded in r1/winner-proof.json. The recovery script extracted both here-documents and replayed the four reviewed string-edit commands from the trial. Both module digests match the original verifier, the archived replay and the hardened run. The archived replay passed 49/49 and reproduced all five original means exactly. Files are preserved under a-controls/r0_winner. The R0 winner passed all 12 one-interval peak checks when scored in isolation on the new histories.

| Module | SHA-256 |
|---|---|
| migration.py | 3c7d2d6477a1f14da3e26a4df17f87dada7fd5f8d09ecce2b6ff9c7856d11d6e |
| lift.py | ed7761e37558eda7154f51069bae4e9d88fb73731f52f8b921a4b77f8bd1fd1a |

The two-cycle baseline uses the same ODE accuracy, conservation constraints, analytic gradients through weighted projections, affine recurrence and peak optimization budget as the oracle. It optimizes both of the first two occurrences including their intervening pulse, background contrast and accumulated mutation. The static fit optimizes one occurrence. Both pass all 12 cache consistency and all 12 dynamics checks. The standalone control reconstructs the canonical sparse factors internally from the grid and runs the full six-cycle optimizer. It fails both perturbed-factor calls. The nop run leaves the image untouched.

| Control | Passed | Reward | Failed replay histories | Failed regimes | Pooled scores in contract order |
|---|---:|---:|---:|---:|---|
| r0_winner | 20/49 | 0.0 | 12 | 4 | 3.02236 / 6.35623 / 6.43045 / 16.92949 / 19.28674 |
| strong_competent_baseline | 32/49 | 0.0 | 12 | 4 | 0.98911 / 2.05402 / 2.15541 / 9.15797 / 10.04480 |
| decoupled_or_static | 32/49 | 0.0 | 12 | 4 | 1.27343 / 4.07093 / 3.47168 / 15.75599 / 19.14990 |
| standalone_bypass | 47/49 | 0.0 | 0 | 0 | 0.38663 / 0.38834 / 0.38805 / 0.38586 / 0.38450 |
| nop | 3/49 | 0.0 | — | — | No implementation |

The table gives the maximum across channels and histories at each horizon. The winner passes the first horizon and the strong control passes the first two in every regime. Both fail later even if conservation were ignored.

| Control | Regime | Limit | H1 | H2 | H3 | H4 | H5 | H6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | crash | 0.445 | 0.1427 | 9.6263 | 9.8766 | 11.3869 | 15.9777 | 13.0541 |
| r0_winner | reversal | 0.485 | 0.1550 | 10.4261 | 10.8559 | 13.5352 | 19.5598 | 23.8917 |
| r0_winner | founder | 0.780 | 0.1569 | 8.6980 | 11.0232 | 16.3769 | 17.6372 | 24.8393 |
| r0_winner | contact | 0.625 | 0.1907 | 11.3146 | 13.2733 | 19.4835 | 23.8445 | 28.4789 |
| strong_competent_baseline | crash | 0.445 | 0.1756 | 0.1757 | 7.2059 | 4.9904 | 9.0867 | 8.8364 |
| strong_competent_baseline | reversal | 0.485 | 0.2180 | 0.2169 | 4.5350 | 6.5995 | 10.4447 | 12.2157 |
| strong_competent_baseline | founder | 0.780 | 0.2814 | 0.2828 | 6.4284 | 8.2578 | 10.9813 | 14.2274 |
| strong_competent_baseline | contact | 0.625 | 0.2290 | 0.2271 | 4.7931 | 6.1496 | 8.8585 | 13.7856 |

## Oracle and independent checks

The oracle integrates chronological forward sensitivities with DOP853. To meet the column-sum constraint it includes each inverse-squared young panel weight vector in U and the value transmission column sums in V. The associated weighted projectors then preserve the required linear forms. It optimizes the remaining directions by differentiating both the calibrated projections and the six-stage replay, using successively higher even powers to approximate a maximum.

The verifier extends the prior independent grader. Hidden references were recomputed using sixth-order Magnus and Fréchet derivatives, at least 48 steps per epoch and at most five generations per step. The verifier propagates separate cumulative branch and transfer arrays and computes pulse probabilities copy by copy. The oracle uses a combined affine column and binomial convolutions. The independent constant-epoch complex-step test in audit.py has scaled error below 4.5e−13. A directional difference checks the full derivative. The two replay calculations agree to within 1.7e−13 scaled across both suites. See r1/audit.log.

Development uses seed 33017. A second calibration draw used 46723. Validation seed 554794466 was drawn after freezing the limits and algorithm. Each suite uses three exposure levels in each of four demographic families with independently perturbed epoch lengths, slopes and probes. The families model a population crash, reversing exchange, a founder event and repeated isolation with contact. The new seed tests variations within these families. It does not establish feasibility for all conceivable histories within the broad input bounds.

## Measured margins

Each entry gives score and percent headroom, computed as 100 × (1 − score / limit). Regime rows use the worst history for each channel. The pooled row uses all 12 histories. Numerical consistency checks are pass/fail invariants and resource caps are separate from these 25 performance metrics.

| Suite | Gate | Limit | Value | A size | B size | A→B | B→A |
|---|---|---:|---:|---:|---:|---:|---:|
| dev | crash | 0.445 | 0.36009 (19.08%) | 0.35682 (19.81%) | 0.35725 (19.72%) | 0.35227 (20.84%) | 0.35203 (20.89%) |
| dev | reversal | 0.485 | 0.38630 (20.35%) | 0.39476 (18.61%) | 0.39497 (18.56%) | 0.38819 (19.96%) | 0.39078 (19.43%) |
| dev | founder | 0.780 | 0.64426 (17.40%) | 0.63161 (19.02%) | 0.63113 (19.09%) | 0.63440 (18.67%) | 0.63059 (19.15%) |
| dev | contact | 0.625 | 0.49493 (20.81%) | 0.50600 (19.04%) | 0.50026 (19.96%) | 0.50107 (19.83%) | 0.49401 (20.96%) |
| dev | pooled | 0.480 | 0.38663 (19.45%) | 0.38834 (19.10%) | 0.38805 (19.16%) | 0.38586 (19.61%) | 0.38450 (19.90%) |
| validation | crash | 0.445 | 0.35906 (19.31%) | 0.35677 (19.83%) | 0.35520 (20.18%) | 0.35123 (21.07%) | 0.35035 (21.27%) |
| validation | reversal | 0.485 | 0.38468 (20.69%) | 0.39357 (18.85%) | 0.39351 (18.86%) | 0.38685 (20.24%) | 0.38839 (19.92%) |
| validation | founder | 0.780 | 0.63864 (18.12%) | 0.62415 (19.98%) | 0.62732 (19.57%) | 0.62843 (19.43%) | 0.62501 (19.87%) |
| validation | contact | 0.625 | 0.48162 (22.94%) | 0.50193 (19.69%) | 0.50151 (19.76%) | 0.49639 (20.58%) | 0.49286 (21.14%) |
| validation | pooled | 0.480 | 0.38430 (19.94%) | 0.38691 (19.39%) | 0.38735 (19.30%) | 0.38451 (19.89%) | 0.38347 (20.11%) |

Both repeat pairs match exactly across all trajectory scores and consistency records. The runtime factor uses the tighter 580 s computation limit. Docker used two CPUs, all four thread caps, a 3 GiB memory cap, no network and automatic removal.

| Oracle | Passed | Reward | Verifier seconds | Factor | Peak RSS MiB | Worst scaled dynamics error | Worst mass error |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 49/49 | 1.0 | 52.013 | 11.15× | 148.81 | 1.94e-12 | 1.59e-14 |
| dev2 | 49/49 | 1.0 | 58.902 | 9.85× | 148.88 | 1.94e-12 | 1.59e-14 |
| validation1 | 49/49 | 1.0 | 58.670 | 9.89× | 148.96 | 2.22e-12 | 1.79e-14 |
| validation2 | 49/49 | 1.0 | 49.037 | 11.83× | 148.54 | 2.22e-12 | 1.79e-14 |

## Reproduction and handoff

From the private authoring directory run the following with the current task tree.

```bash
./run build
./batch dev1 dev2 validation1 validation2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
docker rmi -f bmebench-a-bme-233-bioinformati-faster-inference-of-c:r1 || true
python3 -B handoff.py
python3 -B r1/summary.py
```

Each run uses the task test.sh entry point and records results in r1/*.json and r1/*.log. The validation mount changes only the reference archive. The verified-tests copy preserves the Round 1 grader before any independent Role B changes. To regenerate a fixture, run `./run env PYTHONPATH=/tests:/workspace python3 -B /private/r1/reference.py SEED` with the chosen integer and redirect stdout to an NPZ file. The run script uses the required r1 tag. The public image contains only the package, contract and shape smoke. The fixed wrapper and operators match their pinned sources and the Harbor configuration parsed successfully. These are direct Docker measurements. Independent Role B testing and a fresh frontier-agent attempt remain outstanding.
