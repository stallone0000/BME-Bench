# Role A engineering report · Round 1

## Scope

The unit of work is one interactive C++20 peptide assignment engine. The benchmark uses the pinned implementation and score table mapped in PROVENANCE.md. The score loader, sorted substitution search, residue encoding, qMerizeSequence and 64-lane insertion and probe kernel remain intact. The portable backend, synthetic collections and exact confirmation policy carry forward from Round 0. Live publication, two independently versioned accession feeds, immutable panels and a two-epoch read-side grace period are benchmark extensions. They represent a resource model for publishing index versions. They do not establish clinical efficacy or reproduce a measured deployment. The compbio-gpu base is used in its existing two-CPU, zero-GPU configuration.

I read the previous B-REPORT.md before editing. The archived task and its hidden checks remain in easy-pool. The Round 0 B and C reports and older logs in this directory are historical. Current evidence lives under r1/. PUBLIC-HANDOFF.md covers the new public surface.

## From a single batch to a live index

The winner estimated similarities from sketches, refined a tree cover with residual cohorts and support groups, and searched panel widths, hashes and rows against a static budget. It could freely repack every panel. Restoring just the old costs would leave this approach viable. The new driver keeps the member signatures so the two recovered source files can run unchanged. It sends only the current reference material, commits a layout over the active union, takes observations and emits a screen before receiving another replacement. The verifier controls the two handshakes with pipes. Only the driver reads stdin. Replaying the same references under alternate observations checks history independence as well as simple determinism.

Retirement applies to previously active immutable panel images that cease to appear. A later reintroduction cannot reverse that charge. At every commit the previous retirement and the current one coexist. The peak of that overlapping allocation competes with active storage, complete build writes, read traffic and actual false dispatches. Changing a single lane can retire an entire panel. The same incidence can be present in several sources but must have exactly one physical owner. A record can disappear from one feed while the same hit must survive in another. A greedy fixed order can invalidate images belonging to a feed that did not change.

The reference uses the supplied scoring search with a loss-aware cache. It maintains disjoint assignments, retaining previously published contributions from unaffected sources and reconciling uncovered residual incidences against the current union. It estimates related groups from postings and tiles their support sets with a marginal-gain subset dictionary. Packing jointly prices rows, hash count and expected dispatch by lane load and label multiplicity. Probes accumulate evidence per observed position before exact confirmation. The measured cost uses the certificate and actual firing lanes. There is no target padding, sleep, seed lookup or solver-specific reward rule.

## Hidden grading

The six streams exercise clade structure, ragged lengths, cross-family modules, nonaligned drift, noisy observations and larger collections. Every stream has five epochs. Two independent feeds have changing associations across stable logical bins. Queries include evidence from earlier versions. The edge suite covers loss and threshold boundaries, overlapping positions and repetitions, separators, short fragments, simultaneous assignments, duplicate ownership, withdrawal and re-entry.

The independent C++ auditor expands reference words using the score losses and checks the complete incidence relation, filter images, all result cells, both totals and frame boundaries. The Python verifier compares whole panel bytes independent of panel order, accounts for successive retirements, cross-checks active storage with the auditor and uses rational arithmetic for acceptance. It compiles both the clean driver and the direct member harness. The latter counts calls and lanes in the supplied build kernel. This demonstrates rejection of the tested inline replacement. Instrumentation does not prove the internal behavior of arbitrary C++ on every possible input.

The public smoke is one framing example with empty feeds. The hidden license remains byte-identical to the upstream license. The driver and kernel header are checked against canonical SHA-256 digests. No provenance, seed list, solution or cost evaluator is copied into the image.

## Recovered winner and Docker controls

The original Harbor trial was ksf8svT. The ten reviewed source-writing steps listed in r1/winner-proof.json reproduce both recorded sizes and compare byte for byte to the saved control. The archived Docker replay scored 1.0 on 28/28 checks. All twelve per-batch cost vectors, panel and lane counts, aggregate means and maxima matched the trial. The same two fragments were installed without edits for Round 1.

| Submission | Reward | Checks passed | Scored regimes with measured cost failures | Verifier seconds |
|---|---:|---:|---:|---:|
| dev | 1.0 | 23/23 | 0 | 95.712 |
| fresh | 1.0 | 23/23 | 0 | 92.967 |
| dev-repeat | 1.0 | 23/23 | 0 | 107.434 |
| fresh-repeat | 1.0 | 23/23 | 0 | 108.419 |
| handoff-confirm | 1.0 | 23/23 | 0 | 94.668 |
| r0_winner | 0.0 | 12/19 | 1 | 611.285 |
| strong_competent_baseline | 0.0 | 16/23 | 6 | 92.984 |
| decoupled_or_static | 0.0 | 14/23 | 6 | 118.796 |
| standalone_bypass | 0.0 | 22/23 | 0 | 111.075 |
| nop | 0.0 | 2/17 | — | 15.613 |

Measured regime values follow in contract order. An incomplete stream has no metric vector.

| Control and regime | Storage | Writes | Reads | False | Retired peak |
|---|---:|---:|---:|---:|---:|
| r0_winner / clade_hierarchy | 3.07500 | 0.78412 | 2.56667 | 0.23041 | **6.22672** |
| strong_competent_baseline / clade_hierarchy | 3.46088 | 0.91864 | 10.46667 | 0.16718 | **2.44312** |
| strong_competent_baseline / ragged_length_skew | 3.40815 | 0.90386 | 10.00000 | 0.17191 | **3.27259** |
| strong_competent_baseline / mosaic_cross_clade | 3.52575 | 0.90757 | 10.80000 | 0.17912 | **2.55720** |
| strong_competent_baseline / non_aligned_drift | 3.53509 | 0.93526 | 10.54908 | 0.16811 | **3.09722** |
| strong_competent_baseline / adversarial_query_snr | 3.45529 | 0.90137 | 10.66667 | 0.17085 | **2.37772** |
| strong_competent_baseline / large_scale_metaproteome | 3.39873 | 0.93203 | 10.57500 | 0.17201 | **2.40129** |
| decoupled_or_static / clade_hierarchy | **6.14875** | **2.00000** | 2.00000 | 0.07522 | **12.46690** |
| decoupled_or_static / ragged_length_skew | **6.57190** | **2.00000** | 2.00000 | 0.06862 | **13.15066** |
| decoupled_or_static / mosaic_cross_clade | **6.19388** | **2.00000** | 2.00000 | 0.07362 | **12.61267** |
| decoupled_or_static / non_aligned_drift | **6.21275** | **2.00000** | 2.01575 | 0.07433 | **12.55138** |
| decoupled_or_static / adversarial_query_snr | **6.14654** | **2.00000** | 2.00000 | 0.07480 | **12.29909** |
| decoupled_or_static / large_scale_metaproteome | **6.32113** | **2.00000** | 2.00000 | 0.07283 | **12.73132** |

Bold values exceed the regime ceiling. The recovered winner passed every exact check on the clade hierarchy stream. Its retired peak of 6.22672 bits per current incidence exceeded the 2.08 ceiling. That single violation suffices for a zero reward independently of all incomplete streams.

The following winner streams did not finish the exact audit. They are excluded from the numerical comparison and no pooled vector is inferred.

* ragged_length_skew — truncated output or timeout
* mosaic_cross_clade — truncated output or timeout
* non_aligned_drift — [Errno 32] Broken pipe
* adversarial_query_snr — truncated output or timeout
* large_scale_metaproteome — truncated output or timeout

The strong control uses the same subset retiling and joint panel optimization as the reference. It caches source zero and rebuilds the two revision layers in fixed source priority, reusing all identical images. This passes exactness and four cost axes but changes previously published assignments on overlap. It violates retired memory in all six regimes. The static control uses size-sorted, two-hash, per-bin panels and exact confirmation. The standalone control uses the complete live planner and an equivalent inline filter builder. It passes every numerical check and fails only the direct kernel requirement. The no-op leaves the starter untouched.

## Oracle headroom

The packaged development generator uses offset zero. The independently drawn validation offset was 901461155, selected after freezing the costs and solution. Each set was run twice. The thirty scored output digests matched on each repeat. r1/inputs.json contains input digests from the grammar and snapshot check. r1/audit.py reads the limits from CONTRACT.md and reconstructs both reductions from integer epoch charges. The table reports 100 × (1 − value / limit) in percent.

| Cost | Mean cap | Dev mean | Fresh mean | Regime cap | Dev max | Fresh max |
|---|---:|---:|---:|---:|---:|---:|
| storage | 4.29 | 3.473727 (19.03%) | 3.498979 (18.44%) | 4.38 | 3.536533 (19.26%) | 3.602209 (17.76%) |
| build_writes | 1.12 | 0.908614 (18.87%) | 0.906686 (19.05%) | 1.15 | 0.929544 (19.17%) | 0.941967 (18.09%) |
| read_traffic | 14.0 | 11.590354 (17.21%) | 11.716699 (16.31%) | 14.3 | 11.900000 (16.78%) | 12.133333 (15.15%) |
| false_dispatches | 0.248 | 0.203762 (17.84%) | 0.203758 (17.84%) | 0.253 | 0.206755 (18.28%) | 0.207942 (17.81%) |
| quarantine_peak | 2.03 | 1.690621 (16.72%) | 1.692540 (16.62%) | 2.08 | 1.733099 (16.68%) | 1.711617 (17.71%) |

Binding margins range from 15.152% to 19.257%. Across all individual regime comparisons the widest nonbinding gap was 24.009% on development ragged read traffic. The slowest oracle verifier took 108.419 seconds of 720 (6.64×). The slowest scored stream including the audit took 20.878 seconds of 100 (4.79×).

The outer harness deadline was adjusted from 600 to 720 seconds to accommodate six sequential 100-second safety windows and compilation. This was a metadata and documentation change only. The Docker runner executes the same grader directly throughout. A rebuilt-image confirmation reproduced every development digest under the final metadata. Even at 600 seconds the minimum observed verifier headroom was 5.53×.

## Reproduction

Run in r1/. The launcher uses the prescribed image tag, two CPUs, the four thread limits, 4096 MiB memory, no network, automatic removal and an exit trap. All checks use the packaged tests except the explicit archive replay. The following commands are for an independent rerun. Keep the output directories separate when retaining original evidence.

```bash
./check-winner-source
./run build
./replay-original archive
python3 winner-check.py > winner-proof.json
python3 validate-inputs.py > inputs.json
for n in dev dev-repeat handoff-confirm; do ./run oracle "$n"; done
for n in fresh fresh-repeat; do ./run oracle "$n" "$(cat fresh-offset)"; done
for n in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do ./run "$n" "$n"; done
./audit.py
docker rmi -f bmebench-a-bme-207-bioinformati-megapx-fast-and-space:r1 || true
```

These are local Docker results. Independent Role B review remains pending.
