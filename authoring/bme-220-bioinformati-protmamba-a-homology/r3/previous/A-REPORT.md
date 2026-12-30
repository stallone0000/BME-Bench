# Role A repair, round 2

**Ready for independent Role B verification.** The round 1 passing example reproduces at 76/76 under the saved original verifier. Identical source now scores zero. The revised task scores one archive using two readers, shared recurrent state, staggered observations and boundary costs. All 15 negative controls score zero.

## Mechanism and scope

The fit gate passed on the linked full paper and read-only checkout. See PROVENANCE.md for journal metadata, preprint version, commit, exact code ranges and the separation between paper mechanisms and benchmark extensions. CPU execution in the supplied ARM64 stack supersedes the seed's GPU estimate. There is no model download or training.

The solution modifies the two entry points in the cleaned source package. Real tokenizer cleanup preserves lowercase insertions and removes gaps. Raw offsets and absolute intervals feed the upstream family batch and multiple-span splitter. Original row positions survive relocation. Token and position embeddings run through the retained concatenation, followed by deterministic calibration of three input-dependent memory timescales. Ten edge families, call observers and live perturbations check integration. An independent packer using the final oracle compressor produces the same 12 scored archives but fails four integration checks. The parent independently packs, calibrates, decodes and replays each submission.

The round 1 beam could avoid most refinements and pass both global state averages. In round 2 the preview and full axes measure current-token projections of states cached 16 tokens earlier. Reads alternate every eight tokens after the first preview read at 27. The query direction depends on the later input. Choices for a cached state also affect subsequent switch discrepancies, the paired recurrent block, shifted relocated-residue readout and chain handoff. The storage and channel budgets remain unchanged. Both state planes remain subject to excursion and handoff checks. Cached projections are a new numerical deployment requirement. No clinical, protein activity or fitness outcome is inferred.

The reference optimizes each pair on a 13-component state. A backward quadratic relaxation estimates continuing costs. For the next cached read, the kernel propagates the projection through up to five future transitions and enumerates achievable scalar innovation sums per lane, relaxing the remaining slot count in this estimate. It ranks candidate states by distance to that sorted set and charges the actual projection at its source. The forward search keeps 320 paths, enforces actual tile budgets and prices remaining capacity. A second pass adjusts prices from measured family errors. Selection compares 64 combinations of complete pair trajectories. It never joins trajectory fragments across a state boundary. Two worker threads run the native helper. The verifier receives only bytes.

## Frozen verification

The 12 scored families combine three long homolog, three dense short-chain, three heterogeneous burst and three composition-shift cases. The four regime checks each take a maximum over their three families on each axis. The development inputs are Role B's round 1 set. After freezing all task file hashes in r2/frozen.sha256, r2prepare.py generated independent family seeds and calibration keys using the saved random seed in r2/stress.seed. Selection uses only the published length and density criteria. The edge and integration probes stay fixed. The new suite uses the same generator, so this tests unseen seeds within those regimes. A fresh blind implementation remains Role B's responsibility.

* Development covers 11701–14920 tokens, 6.62%–13.28% moved, mean 10.706%.
* Fresh stress covers 11041–14738 tokens, 8.54%–13.65% moved, mean 10.345%.

| Run | Checks | Reward | Seconds | RSS MiB | Cgroup MiB | 580 s ratio |
| --- | --- | --- | --- | --- | --- | --- |
| dev-1 | 76/76 | 1.0 | 67.799 | 658.48 | 755.34 | 8.55× |
| dev-2 | 76/76 | 1.0 | 69.248 | 664.66 | 762.43 | 8.38× |
| stress-1 | 76/76 | 1.0 | 63.63 | 648.47 | 745.39 | 9.12× |
| stress-2 | 76/76 | 1.0 | 67.04 | 658.57 | 755.72 | 8.65× |

The two runs per suite agree exactly on all 12 archive hashes and per-family metrics. RSS uses the maximum of parent and child high water marks. The final line of each run log records container memory.peak in bytes. The internal time limit is 580 s under a 600 s outer timeout. Each run used the exact requested development image tag, no network, CPU only, 2 CPUs, 4 GiB container memory and all four thread settings at 2. These are direct Docker runs. Earlier Harbor receipts predate this repair.

## Numerical margins

Margin is 100 × (1 − measured / limit), computed before display rounding. Max means the largest family measurement across the four regime maxima. Excursion covers all U, V and Z components and times on scored inputs. Unscored probes also enforce the bound.

| Lock | Limit | Development | Margin | Fresh | Margin |
| --- | --- | --- | --- | --- | --- |
| switch suite | 0.00935 | 0.00753486 | 19.41% | 0.00743969 | 20.43% |
| preview suite | 0.000192 | 0.00015490 | 19.32% | 0.00015292 | 20.35% |
| full suite | 0.000149 | 0.00012207 | 18.08% | 0.00012108 | 18.74% |
| shared suite | 0.093 | 0.07534739 | 18.98% | 0.07529000 | 19.04% |
| moved suite | 0.0705 | 0.05684300 | 19.37% | 0.05652006 | 19.83% |
| handoff suite | 0.0608 | 0.04906132 | 19.31% | 0.04871692 | 19.87% |
| switch max | 0.00985 | 0.00780873 | 20.72% | 0.00784459 | 20.36% |
| preview max | 0.000205 | 0.00016305 | 20.46% | 0.00016345 | 20.27% |
| full max | 0.000166 | 0.00012820 | 22.77% | 0.00012761 | 23.13% |
| shared max | 0.097 | 0.07847100 | 19.10% | 0.07787819 | 19.71% |
| moved max | 0.074 | 0.05909287 | 20.14% | 0.05874302 | 20.62% |
| handoff max | 0.064 | 0.05088540 | 20.49% | 0.05051268 | 21.07% |
| excursion | 1.56 | 1.25907359 | 19.29% | 1.27302592 | 18.40% |

Discrete locks require exact compliance. Both suites passed every check on both runs. Coordinates and arrays are exact, tile length is 19 bytes per lane per 32 tokens, refinement count is at most four, offsets are strictly increasing, inactive bits and padded samples are zero and exact integers receive no refinements. Frozen source, hook propagation, no input mutation, repeatability and resource checks passed. The single public smoke case passed. A separate scalar audit in r2scalar.py decoded each nibble and refinement, advanced the states per lane and checked all six scores and excursion at 15 lengths from 27 to 257, including query onset, partial tiles and chain crossings. See r2/scalar.log.

## Counterexample and controls

The archived C++ file in b-controls/r1/tuned_beam.cpp and the copy under a-controls/plain512 match byte for byte. With weights [0.55, 1, 2, 340, 1.8, 36, 20, 0.05, 0.15], r2/r1-reproduction reproduces all six of Role B's published means at full precision. Switch, shared, moved and handoff means are identical in the revised run. The only changed scores are the two newly defined cache observations. The plain256 variant uses continuous penalty 2.2 for c22. The plain256c18 variant also tests the published W512 vector at width 256.

The adapted forward controls price both cached reads at their source time using the exact future coefficients, giving them the available offline information. The search remains single-pass, jointly enumerating the legal pair choices. The sweeps use the following weights in the archived parameter order, followed by preview and full cache prices.

| Variant | Original nine weights | Cache prices |
|---|---|---|
| a | 0.55, 1, 2, 340, 1.8, 36, 20, 0.05, 0.15 | 8000, 8000 |
| b | 0.46, 1, 1.35, 119, 0.3, 43, 6, 0.05, 0.15 | 16000, 10000 |
| c | 0.55, 1, 2, 340, 1.8, 42, 8, 0.05, 0.15 | 25000, 15000 |
| strong_competent_baseline, W512 | same as a | 50000, 26000 |
| wide1024 | 0.55, 1, 2, 290, 1.2, 40, 12, 0.05, 0.15 | 30000, 14000 |

The two_step ablation goes beyond this baseline class, retaining the backward relaxation and scarcity pricing with W512 but using two steps of discrete prediction and one pass. The static control rounds samples and selects the best four local refinements. The standalone bypass is r2_bypass. The starter returns no valid archives, so its verifier omits the suite reductions. Regimes ≥2 counts regimes with failures on at least two family maxima. The data columns are suite means, with exact unrounded case data under r2/<control>/results.json. See r2/controls.json for the per-regime axes.

| Control | Reward | Checks | Seconds | switch | preview | full | shared | moved | handoff | Failed suite axes | Regimes ≥2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 9/67 | 1.472 | – | – | – | – | – | – | – | – |
| r2_bypass | 0.0 | 72/76 | 67.583 | 0.0075349 | 0.0001549 | 0.0001221 | 0.0753474 | 0.0568430 | 0.0490613 | – | 0/4 |
| decoupled_or_static | 0.0 | 40/76 | 4.266 | 0.3548254 | 0.9661661 | 0.5896016 | 27.4204057 | 12.0647091 | 2.8042692 | switch, preview, full, shared, moved, handoff | 4/4 |
| plain256 | 0.0 | 57/76 | 23.278 | 0.0018478 | 0.0539783 | 0.0506331 | 0.0341023 | 0.0323587 | 0.0355439 | preview, full | 4/4 |
| plain256c18 | 0.0 | 58/76 | 22.701 | 0.0019958 | 0.0542070 | 0.0503351 | 0.0340710 | 0.0323455 | 0.0361653 | preview, full | 4/4 |
| plain512 | 0.0 | 58/76 | 38.824 | 0.0016305 | 0.0536328 | 0.0503319 | 0.0336974 | 0.0317609 | 0.0341651 | preview, full | 4/4 |
| tuned256a | 0.0 | 56/76 | 20.167 | 0.0122327 | 0.0027279 | 0.0005841 | 0.0750497 | 0.0673538 | 0.0524923 | switch, preview, full | 4/4 |
| tuned512a | 0.0 | 56/76 | 35.743 | 0.0103405 | 0.0017924 | 0.0003959 | 0.0744961 | 0.0651743 | 0.0494066 | switch, preview, full | 4/4 |
| tuned256b | 0.0 | 54/76 | 22.054 | 0.0257879 | 0.0028571 | 0.0006931 | 0.0904226 | 0.0728445 | 0.0718277 | switch, preview, full, moved, handoff | 4/4 |
| tuned512b | 0.0 | 56/76 | 35.347 | 0.0230775 | 0.0018430 | 0.0004492 | 0.0901367 | 0.0691412 | 0.0673256 | switch, preview, full, handoff | 4/4 |
| tuned256c | 0.0 | 54/76 | 21.029 | 0.0150819 | 0.0026091 | 0.0005557 | 0.0850156 | 0.0770905 | 0.0711713 | switch, preview, full, moved, handoff | 4/4 |
| tuned512c | 0.0 | 55/76 | 33.559 | 0.0131627 | 0.0016810 | 0.0003491 | 0.0860920 | 0.0742367 | 0.0676765 | switch, preview, full, moved, handoff | 4/4 |
| strong_competent_baseline | 0.0 | 54/76 | 38.698 | 0.0153333 | 0.0017007 | 0.0003287 | 0.0939292 | 0.0863646 | 0.0619397 | switch, preview, full, shared, moved, handoff | 4/4 |
| wide1024 | 0.0 | 55/76 | 61.938 | 0.0135474 | 0.0011273 | 0.0002644 | 0.0848066 | 0.0741702 | 0.0600187 | switch, preview, full, moved | 4/4 |
| two_step | 0.0 | 58/76 | 41.737 | 0.0085477 | 0.0003546 | 0.0001529 | 0.0766387 | 0.0568398 | 0.0497693 | preview, full | 2/4 |

### Strong baseline maxima

| Regime | switch | preview | full | shared | moved | handoff |
| --- | --- | --- | --- | --- | --- | --- |
| F5_regime_long_homologs | 0.0152989 | 0.0017211 | 0.0003705 | 0.0940728 | 0.0889529 | 0.0639749 |
| F6_regime_short_dense_chains | 0.0163290 | 0.0018227 | 0.0003940 | 0.0983571 | 0.0839430 | 0.0625286 |
| F7_regime_heterogeneous_bursty | 0.0152270 | 0.0017107 | 0.0003253 | 0.0943790 | 0.0893291 | 0.0625082 |
| F8_regime_near_cap_compositional | 0.0157135 | 0.0017306 | 0.0003347 | 0.0972325 | 0.0880613 | 0.0668675 |

All reported discrimination is empirical. No conclusion about every possible solver or a new frontier-agent trial follows from these runs.

## Reproduction and anonymity

From this authoring directory, rebuild with the command in r2stage.sh using the authorized dev tag. Run r2batch.sh with dev-1 dev-2 stress-1 stress-2 or the control names as arguments. The wrapper checks the frozen hashes before each run. Run r2scalar.sh for smoke and boundary checks. The old-verifier check uses r2run.sh plain512 r1-reproduction with the absolute r2/old/tests path as its third argument. r2report.py verifies the receipts and regenerates the report and status. The tagged image is removed after verification.

The case-insensitive audit in r2audit.py includes solution and verifier sources, checks 14 files and writes the ten public hashes in PUBLIC-HANDOFF.md. The unmodified license matches upstream. There are no public archives, local paths, model identifiers or personal account names. The source links, experiment variants, seeds and receipts remain private.
