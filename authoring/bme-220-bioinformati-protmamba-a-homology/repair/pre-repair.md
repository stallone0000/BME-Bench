# Role A execution report

## Scope and grounding

This CPU task tests low-bit storage of the activation stream for replay of a recurrent protein encoder. See PROVENANCE.md for the pinned sources. The input contains synthetic, unaligned homolog families. The paper's ordered context, relocated patches and restored position indices determine the actual activation stream. The original tokenizer, concatenation, segment split and token/position embedding code run on every family. The cleaned modules rename the batch classes to SegmentBatch and SpanBatch and the embedding module to PositionBlock. Both pack and compress must be implemented in place. A separate process checks use of all five required calls. The judge hashes immutable source, independently reconstructs every coordinate, decodes bytes and recomputes the state deviations from the frozen front end.

The extension uses seeded calibration projections and a small diagonal selective scan in place of external fused blocks. It measures numerical replay only. There are no pretrained model predictions, fitness claims, or patient-facing safety claims. The benchmark's safety conditions concern storage legality, coordinate fidelity and bounded state deviation.

## Challenge and oracle

Every lane has a signed four-bit base and only four optional half-steps per 32 real or padded samples. Storage is exactly 19 bytes per lane per tile. An error can survive across tiles and chains. Optimizing one retention horizon can hurt the others. The readout samples the state immediately before a moved residue, whereas the handoff samples all components after the last serialized token. Context boundaries and mask boundaries need different treatment.

The oracle compiles a C++17 kernel and installs two Python methods in the vendored modules. It searches all three local rounding choices in a beam stratified by refinements spent. It prices propagated component errors, projected errors and row ends together. A discounted residual cost and deduplication of nearby state triples preserve alternatives until traceback. Refinement counters reset at tile edges, numerical states do not. A second pass reweights high normalized errors and can replace complete lane trajectories when this reduces the worst relative cost. No state is spliced across time. The independent decoder never imports the oracle.

## Final Docker runs

Harbor 0.28.0 loaded task.toml with two CPUs, zero GPUs and the in-container verifier. The actual checks used build.sh and run.sh with the authorized image tag, no network, two threads, automatic container removal and a 3 GiB memory limit. No weights, installs or GPU allocation. Logs in results/ include elapsed verifier times and cgroup memory. The largest measured oracle peak was 644759552 bytes (614.89 MiB), the longest verification 34.559 s, giving 17.4× timeout headroom. This is Docker verification and local Harbor schema loading. No frontier agent trial was run.

| Suite | Seed | Rewards | Verify seconds | Input + archive SHA-256 |
|---|---:|---|---|---|
| Dev | 7819763 | 1.0, 1.0 | 26.083, 25.721 | a64f2867d89d35bf8ed814bb23b7660dacb776f88793eee8f38d7d4c1b182bdb |
| Fresh | 5508280391003 | 1.0, 1.0 | 26.298, 25.741 | 375cfe865161e43638520f044cd2ab8788c62d72f618a0a9823b35e189428ca2 |
| Recheck | 141922867382946 | 1.0, 1.0 | 34.559, 33.526 | bba2a0e13dfd5561ff5ff69a6d78be2d0ed20e45743dc49d9ee7296a8bf5b919 |
| Extra | 98632015776715 | 1.0, 1.0 | 31.286, 32.447 | e90c853bd70d047b0317523094f6a81a95f402e73c37f1d28b0f60fd4d4fbfc6 |

The digest covers the complete returned binary stream including lengths, IDs and positions. Repeated results match bit for bit. The fresh suite holds the regime definitions fixed and changes the seed for every sequence, span schedule and projection. Two earlier stress draws also passed twice. During calibration, one draw had only 12.6% margin on the handoff cap. The final family ceilings for slow, moved and handoff were adjusted before the last three stress draws. Pooled limits stayed fixed. A further trial passed but had an 8.36% handoff margin. I added trajectory reweighting and reran that draw (recheck) as well as the dev suite and another independent seed (final). To keep the additional trajectories within the desired excursion margin I penalized large component deviations and balanced the intermediate component more tightly. The last holdback seed was drawn after all algorithm and ceiling changes. Earlier logs are in results/first/, results/second/ and results/third/.

## Numerical margins

Each percentage is 100 × (ceiling − observed) / ceiling. A family row uses the worst of the 12 values independently per metric. Comparisons use full precision.

| Check | Ceiling | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Mean Fast | 0.0334 | 0.02742580 | 17.89% | 0.02723120 | 18.47% |
| Mean Intermediate | 0.0333 | 0.02730432 | 18.01% | 0.02778028 | 16.58% |
| Mean Slow | 0.0352 | 0.02887181 | 17.98% | 0.02856463 | 18.85% |
| Mean Moved | 0.01105 | 0.00905070 | 18.09% | 0.00901002 | 18.46% |
| Mean Handoff | 0.00756 | 0.00620496 | 17.92% | 0.00621386 | 17.81% |
| Family Fast | 0.0355 | 0.02907498 | 18.10% | 0.02912892 | 17.95% |
| Family Intermediate | 0.036 | 0.02948379 | 18.10% | 0.02958425 | 17.82% |
| Family Slow | 0.038 | 0.03062275 | 19.41% | 0.03089610 | 18.69% |
| Family Moved | 0.015 | 0.01217245 | 18.85% | 0.01243282 | 17.11% |
| Family Handoff | 0.00988 | 0.00773945 | 21.67% | 0.00778366 | 21.22% |
| Absolute peak | 1.3 | 1.08429674 | 16.59% | 1.00082965 | 23.01% |

| Supplemental check | Recheck | Margin | Extra | Margin |
|---|---:|---:|---:|---:|
| Mean Fast | 0.02765773 | 17.19% | 0.02757403 | 17.44% |
| Mean Intermediate | 0.02823220 | 15.22% | 0.02773239 | 16.72% |
| Mean Slow | 0.02825208 | 19.74% | 0.02862269 | 18.69% |
| Mean Moved | 0.00910744 | 17.58% | 0.00900962 | 18.46% |
| Mean Handoff | 0.00628712 | 16.84% | 0.00614963 | 18.66% |
| Family Fast | 0.02849999 | 19.72% | 0.02893974 | 18.48% |
| Family Intermediate | 0.02956314 | 17.88% | 0.02946856 | 18.14% |
| Family Slow | 0.03003201 | 20.97% | 0.03124396 | 17.78% |
| Family Moved | 0.01226541 | 18.23% | 0.01224469 | 18.37% |
| Family Handoff | 0.00805872 | 18.43% | 0.00805317 | 18.49% |
| Absolute peak | 1.05016399 | 19.22% | 1.00992757 | 22.31% |

| Exact invariant | Dev | Fresh |
|---|---|---|
| Required call sites, frozen prefixes and array schema | 12/12 | 12/12 |
| IDs and original positions | 12/12 | 12/12 |
| Byte count, reserved bits, signed nibbles, ordered exceptions and zero padding | 12/12 | 12/12 |
| All samples bracketed, no more than four refinements per tile and lane | 12/12 | 12/12 |

These discrete conditions have zero permitted violations. The extra private boundary check covers touching and full spans, ambiguous symbols, terminal gaps, one-residue chains, tile edges and malformed headers or tails.

## Negative controls

| Control | Integration | Reward | Cause |
|---|---|---:|---|
| nop | fail | 0.0 | Untouched pack entry point |
| standalone_bypass | fail | 0.0 | Independent serializer and a separate complete compressor pass their own interface smoke. The actual package remains untouched. |
| decoupled_or_static | pass | 0.0 | Per-tile pointwise squared-error minimizer violates all five means and the peak bound |
| strong_competent_baseline | pass | 0.0 | Both readout and handoff means exceed the limits |

The strongest control shares the archive encoder, calibrated signal, event weights and initial quadratic objective with the oracle. It uses exhaustive five-sample receding horizons with terminal state value, adaptive slot prices, three price restarts, then up to six refinement sweeps. Single and paired edits within a tile use the exact quadratic effect on the entire remaining stream, including later tiles, with a backward cost matrix and adjoint. It keeps the best trajectory per lane. It passes the exact and peak requirements.

| Control | Fast | Intermediate | Slow | Moved | Handoff | Peak |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.049331107 | 0.211749755 | 1.526408343 | 0.583722778 | 0.575034329 | 9.031348232 |
| strong_competent_baseline | 0.031731622 | 0.031746729 | 0.033497390 | 0.013506438 | 0.012130180 | 1.248961865 |

The strong control fails at least one family ceiling in 10 of 12 regimes. In 5 it fails **both** moved and handoff. All other family errors are below their caps. The following rows use the verifier's zero-based IDs.

| ID | Family variation | Tokens | Moved | Handoff | Failed |
|---:|---|---:|---:|---:|---|
| 0 | short conserved chains | 9327 | 0.009465651 | 0.008489216 | none |
| 1 | four divergent clades | 9094 | 0.011112888 | 0.010718191 | Handoff |
| 2 | multi-span two-clade families | 8983 | 0.013249010 | 0.012606797 | Handoff |
| 3 | single long patches | 9155 | 0.015064392 | 0.011798869 | Moved, Handoff |
| 4 | high deletion and insertion rates | 8498 | 0.016662785 | 0.014650595 | Moved, Handoff |
| 5 | long periodic chains | 9111 | 0.017770854 | 0.011849974 | Moved, Handoff |
| 6 | short variable fragments | 8928 | 0.009811737 | 0.009290823 | none |
| 7 | insertion-rich low drift | 10125 | 0.012826835 | 0.013131077 | Handoff |
| 8 | high divergence with unknowns | 9103 | 0.012449269 | 0.011004393 | Handoff |
| 9 | tandem repeats | 9576 | 0.010307530 | 0.009941760 | Handoff |
| 10 | alternating composition bias | 9598 | 0.016720915 | 0.014981694 | Moved, Handoff |
| 11 | long heterogeneous clades | 9462 | 0.016635391 | 0.017098774 | Moved, Handoff |

## Audit trail

Build with bash build.sh from the private authoring directory. Run bash run.sh oracle or supply a control name without its extension. The optional second argument is the absolute path to the verifier directory for a different seed. The fresh directory is holdback/. Scripts enforce two CPUs, all four two-thread environment settings and automatic removal. The public manifest is in PUBLIC-HANDOFF.md. results/manifest.sha256 also covers solution and tests. No development-only assets are copied into the public workspace.
