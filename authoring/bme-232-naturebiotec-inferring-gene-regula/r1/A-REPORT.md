# Role A · Round 1 · Causal two-context atlas transfer

## Scope and upstream lineage

Read the full prior B report before editing. Verified the pinned local upstream checkout and audited its Net, EWC, motif graph and binding code. See PROVENANCE.md for source paths, version and paper mapping. The task remains one synthetic single-target multiome inverse problem. No clinical or experimental validation is claimed. There are no external model or data downloads.

The public first-layer transfer, calibrated diagonal and graph penalty, cosine kernel and strength reduction are retained. Queries still require signed uniform-order marginal allocations with both nonlinear layers active. One transfer determines all five readouts. The kernel and marginal checks are independent of estimator internals. Each stream contains two atlas-derived context networks. Conditional accessibility with calibrated residuals provides pairing evidence in addition to the registration process. Two serial stages conserve the context fractions. Only the target channel mixes their responses, on matched input profiles. A registration change reinitializes instrument polarity while the same lane can carry its offset forward. Triplet noise has full covariance and shared damage. This measurement model is a benchmark addition.

## Irreversible stream and scoring

Each of four regimes contains 896 independent targets, each with six alternating releases. The generator yields one packet, then the worker validates and copies the estimate, checks the adjusted network's four explanations and accumulates error before resuming the generator. Each stream has a separate mutable dictionary. Interleaved replay checks reproducibility. Hard checks also cover immutable prefixes, upstream behavior, isolated allocation calls, edge cases, allocation accuracy, feasibility, input integrity and peak RSS. Late errors have greater weight. Each normalized RMS loss has its own regime ceiling and a stricter pooled constraint than the mean of the four ceilings.

| Regime | Distinguishing factors |
|---|---|
| 1 | Sticky lanes, short releases, moderate residence and correlated noise |
| 2 | Cyclic drift, long residence, dense antagonistic motifs, heterogeneous covariance and frequent damage |
| 3 | Sparse transitions, isolated nodes, correlated RNA and high accessibility dropout |
| 4 | Nonstationary registration, block motifs, larger polarity shifts and stronger gating |

The two programs can jointly have 5,280² candidate pairs before accounting for 12 registration and polarity states. The reference uses a pruned discrete filter, reuses fixed hidden activations and integrates over damage. It introduces the second context at its first possible contribution, retains a bounded set of pairs and returns the incoming marginal mean. This is approximate. On small unpruned Cartesian checks with scalar network calls, 24 causal means agreed within 1.09e−10 (a-controls/independent_check.py and r1/dense-check). Exact subset allocations are calculated separately. The verifier compares their signed values to a float64 reference.

## Winner provenance and controls

The trajectory for trial bme-232-naturebiotec-inferring-g__Y2fnqY5 contains three source edits. Replayed against archived stubs, these recovered both modules including the nonlinear posterior quadrature and projected optimization. Their hashes and edit script are in a-controls/r0_winner. The archived verifier rerun scored 96/96 with the same per-case records as Harbor except peak RSS. Neither module needed a compatibility adapter. Every scored release retained the signed allocation audit.
 
Numbers of failed ceilings appear in regime order followed by pooled. The last five columns show pooled losses.

| Control | Reward | Checks passed | Seconds | Failed ceilings | Transfer | Binding | TF | RE | Expression |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 24/49 | 276.12 | 5 / 5 / 5 / 5 / 5 | 1.080568 | 1.075940 | 1.121604 | 1.134909 | 1.063424 |
| strong_competent_baseline | 0.0 | 24/49 | 172.28 | 5 / 5 / 5 / 5 / 5 | 0.637935 | 0.687047 | 0.654848 | 0.664969 | 0.607316 |
| decoupled_or_static | 0.0 | 24/49 | 105.50 | 5 / 5 / 5 / 5 / 5 | 0.912422 | 0.936562 | 0.961070 | 0.975947 | 0.859043 |
| standalone_bypass | 0.0 | 4/18 | 0.02 | entry points | — | — | — | — | — |
| nop | 0.0 | 4/18 | 0.03 | entry points | — | — | — | — | — |
| moment_drift | 0.0 | 29/49 | 81.91 | 0 / 5 / 5 / 5 / 5 | 0.481131 | 0.522036 | 0.456829 | 0.479419 | 0.432598 |
| marginal_map | 0.0 | 48/49 | 88.26 | 0 / 1 / 0 / 0 / 0 | 0.448941 | 0.488147 | 0.426255 | 0.440727 | 0.384627 |

* The winner integrates each release in isolation. It cannot disambiguate the two contexts or remove the polarity offset under this measurement law.
* The strong two-release baseline carries the exact mixture fractions and propagates the unconditional boundary registration distribution. It recomputes a joint posterior on the last two releases with fresh transfer priors and the full nonlinear observation law, polarity, pairing, damage and attribution calculations. When both programs first enter together it uses the leading 119 prior hypotheses per context for large panels.
* The decoupled estimator retains the streaming filter but assumes instantaneous channel replacement.
* The standalone implementation installs a complete estimator behind predict.py only. The private standalone-smoke run checked its estimates and allocations on six releases. The prescribed imports still resolve to stubs. Nop leaves both modules untouched.
* The additional moment_drift ablation approximates signed drift by a rank-one Gaussian covariance contribution. It fails three regimes and every pooled ceiling. The two-release baseline above is the required strong control.
* The marginal MAP control has the same streaming inference as the reference. It returns the most probable signed support. All five pooled scores pass, but regime 2 TF edges score 0.428190 against 0.415. This isolates the contribution of the per-regime constraint.

## Calibration and untouched validation

The full-size calibration runs used 913017 and 238107. Initial limits used the mean losses divided by 0.80 per regime and 0.815 pooled, rounded to three decimals. Seed 2118223833 passed but had only 11.80% margin on regime 2 RE. Counted it as calibration and revised only that ceiling from 0.423 to 0.442. The sample generator, readouts, reference and all other limits stayed fixed. Initial reports are retained separately. After freezing the final files in r1/frozen.sha256, drew validation seed 1216403251. Only the worker seed changes. The paired runs for each seed have identical 25-element loss vectors. Headroom is 100 × (1 − loss/cap).

| Run | Reward | Checks | Worker seconds | 600 s ratio | Peak MiB | Margin range |
|---|---:|---:|---:|---:|---:|---:|
| dev-1 | 1.0 | 49/49 | 79.913 | 7.51× | 539.20 | 18.428–23.436% |
| dev-2 | 1.0 | 49/49 | 80.239 | 7.48× | 539.01 | 18.428–23.436% |
| holdout-1 | 1.0 | 49/49 | 106.378 | 5.64× | 539.16 | 15.034–23.830% |
| holdout-2 | 1.0 | 49/49 | 94.108 | 6.38× | 539.06 | 15.034–23.830% |

| Scope | Axis | Ceiling | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
| R1 | Transfer | 0.568 | 0.446269 | 21.431% | 0.457220 | 19.503% |
| R1 | Binding | 0.621 | 0.487586 | 21.484% | 0.499348 | 19.590% |
| R1 | TF | 0.556 | 0.439276 | 20.994% | 0.454791 | 18.203% |
| R1 | RE | 0.581 | 0.444837 | 23.436% | 0.453257 | 21.987% |
| R1 | Expression | 0.515 | 0.407033 | 20.964% | 0.407449 | 20.884% |
| R2 | Transfer | 0.431 | 0.346844 | 19.526% | 0.341382 | 20.793% |
| R2 | Binding | 0.474 | 0.380325 | 19.763% | 0.376493 | 20.571% |
| R2 | TF | 0.415 | 0.337308 | 18.721% | 0.335096 | 19.254% |
| R2 | RE | 0.442 | 0.346333 | 21.644% | 0.341912 | 22.644% |
| R2 | Expression | 0.371 | 0.300042 | 19.126% | 0.300060 | 19.121% |
| R3 | Transfer | 0.497 | 0.401547 | 19.206% | 0.392090 | 21.109% |
| R3 | Binding | 0.545 | 0.439361 | 19.383% | 0.431347 | 20.854% |
| R3 | TF | 0.468 | 0.358889 | 23.314% | 0.365482 | 21.906% |
| R3 | RE | 0.497 | 0.399605 | 19.597% | 0.378563 | 23.830% |
| R3 | Expression | 0.445 | 0.354114 | 20.424% | 0.345628 | 22.331% |
| R4 | Transfer | 0.353 | 0.286686 | 18.786% | 0.291052 | 17.549% |
| R4 | Binding | 0.377 | 0.306540 | 18.690% | 0.309216 | 17.980% |
| R4 | TF | 0.329 | 0.262715 | 20.147% | 0.279537 | 15.034% |
| R4 | RE | 0.345 | 0.276317 | 19.908% | 0.280623 | 18.660% |
| R4 | Expression | 0.315 | 0.254559 | 19.188% | 0.259276 | 17.690% |
| Pooled | Transfer | 0.454 | 0.370337 | 18.428% | 0.370436 | 18.406% |
| Pooled | Binding | 0.495 | 0.403453 | 18.494% | 0.404101 | 18.363% |
| Pooled | TF | 0.434 | 0.349547 | 19.459% | 0.358727 | 17.344% |
| Pooled | RE | 0.453 | 0.366773 | 19.035% | 0.363589 | 19.738% |
| Pooled | Expression | 0.404 | 0.328937 | 18.580% | 0.328103 | 18.786% |

## Reproduction and handoff

The private run launcher uses the specified Round 1 image, automatic removal, cleanup trap, 2 CPUs, four thread caps at 2, no network and a 4 GiB container limit. PyTorch uses one worker thread internally. The worker RSS guard is 3072 MiB. The runtime ratio uses measured verifier seconds including all 21,504 scored calls. Docker build and startup are outside that measurement. The only public check is a shape and finiteness smoke test. Harbor 0.28.0 loaded the task configuration. Role A ran the worker directly inside Docker. No Round 1 Harbor solver gate has been run.

From the benchmark root, rebuild the tagged image from the task environment. The private launcher r1/repeat runs the installed solution on both seeds. Use r1/check with control names to replay controls. The results, console and reward files live in r1/<run>. The script r1/validate.py checks frozen hashes, contract table equality, the archived winner replay, full-precision margins and deterministic reruns. The public file digest and anonymity scan are in PUBLIC-HANDOFF.md. Prior B and C reports refer to Round 0.
