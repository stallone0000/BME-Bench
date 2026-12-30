# Role A repair, round 2

**Ready for independent Role B verification.** The round 1 passing example reproduces at 76/76 under the saved original verifier. Identical source now scores zero. The revised task scores one archive using two readers, shared recurrent state, staggered observations and boundary costs. All @NUMBER@ negative controls score zero.

## Mechanism and scope

The fit gate passed on the linked full paper and read-only checkout. See PROVENANCE.md for journal metadata, preprint version, commit, exact code ranges and the separation between paper mechanisms and benchmark extensions. CPU execution in the supplied ARM64 stack supersedes the seed's GPU estimate. There is no model download or training.

The solution modifies the two entry points in the cleaned source package. Real tokenizer cleanup preserves lowercase insertions and removes gaps. Raw offsets and absolute intervals feed the upstream family batch and multiple-span splitter. Original row positions survive relocation. Token and position embeddings run through the retained concatenation, followed by deterministic calibration of three input-dependent memory timescales. Ten edge families, call observers and live perturbations check integration. An independent packer using the final oracle compressor produces the same 12 scored archives but fails four integration checks. The parent independently packs, calibrates, decodes and replays each submission.

The round 1 beam could avoid most refinements and pass both global state averages. In round 2 the preview and full axes measure current-token projections of states cached 16 tokens earlier. Reads alternate every eight tokens after the first preview read at 27. The query direction depends on the later input. Choices for a cached state also affect subsequent switch discrepancies, the paired recurrent block, shifted relocated-residue readout and chain handoff. The storage and channel budgets remain unchanged. Both state planes remain subject to excursion and handoff checks. Cached projections are a new numerical deployment requirement. No clinical, protein activity or fitness outcome is inferred.

The reference optimizes each pair on a 13-component state. A backward quadratic relaxation estimates continuing costs. For the next cached read, the kernel propagates the projection through up to five future transitions and enumerates achievable scalar innovation sums per lane, relaxing the remaining slot count in this estimate. It ranks candidate states by distance to that sorted set and charges the actual projection at its source. The forward search keeps 320 paths, enforces actual tile budgets and prices remaining capacity. A second pass adjusts prices from measured family errors. Selection compares 64 combinations of complete pair trajectories. It never joins trajectory fragments across a state boundary. Two worker threads run the native helper. The verifier receives only bytes.

## Frozen verification

The 12 scored families combine three long homolog, three dense short-chain, three heterogeneous burst and three composition-shift cases. The four regime checks each take a maximum over their three families on each axis. The development inputs are Role B's round 1 set. After freezing all task file hashes in r2/frozen.sha256, r2prepare.py generated independent family seeds and calibration keys using the saved random seed in r2/stress.seed. Selection uses only the published length and density criteria. The edge and integration probes stay fixed. The new suite uses the same generator, so this tests unseen seeds within those regimes. A fresh blind implementation remains Role B's responsibility.

* Development covers @DEV@.
* Fresh stress covers @STRESS@.

@CHECKS@

The two runs per suite agree exactly on all 12 archive hashes and per-family metrics. RSS uses the maximum of parent and child high water marks. The final line of each run log records container memory.peak in bytes. The internal time limit is 580 s under a 600 s outer timeout. Each run used the exact requested development image tag, no network, CPU only, 2 CPUs, 4 GiB container memory and all four thread settings at 2. These are direct Docker runs. Earlier Harbor receipts predate this repair.

## Numerical margins

Margin is 100 × (1 − measured / limit), computed before display rounding. Max means the largest family measurement across the four regime maxima. Excursion covers all U, V and Z components and times on scored inputs. Unscored probes also enforce the bound.

@MARGINS@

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

@CONTROLS@

### Strong baseline maxima

@STRONG@

All reported discrimination is empirical. No conclusion about every possible solver or a new frontier-agent trial follows from these runs.

## Reproduction and anonymity

From this authoring directory, rebuild with the command in r2stage.sh using the authorized dev tag. Run r2batch.sh with dev-1 dev-2 stress-1 stress-2 or the control names as arguments. The wrapper checks the frozen hashes before each run. Run r2scalar.sh for smoke and boundary checks. The old-verifier check uses r2run.sh plain512 r1-reproduction with the absolute r2/old/tests path as its third argument. r2report.py verifies the receipts and regenerates the report and status. The tagged image is removed after verification.

The case-insensitive audit in r2audit.py includes solution and verifier sources, checks 14 files and writes the ten public hashes in PUBLIC-HANDOFF.md. The unmodified license matches upstream. There are no public archives, local paths, model identifiers or personal account names. The source links, experiment variants, seeds and receipts remain private.
