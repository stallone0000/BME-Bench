# Role A · Round 2 · Live peptide publication

## Scope and grounding

This is one CPU C++20 integration task in T05_CSB on the compbio-gpu ARM64 image. The private source record is in `PROVENANCE.md`. I verified the local MegaPX checkout at `dcb1846411ff13291f264df4d6c7f0dcc7c90784` and compared `data/matrix/blosum62` byte for byte with the packaged scores. The task retains the mutation and scoring path, forward five-residue keys, interleaved filter construction, peptide-to-bin thresholding and cross-panel aggregation. The synthetic workloads and channel accounting are benchmark extensions. The bandwidth and retention scores model a deployment and do not claim measured hardware throughput or clinical performance.

## Failure mechanism

The previous winner searches several support factorizations, packs lanes, sizes filters, and preserves panels that still cover live incidences. It prices retirement at the level of whole sources and treats position as irrelevant. Round 2 separates the release schedule of each source into two cohorts. The two rosters can disagree on every bin. Revising one cohort can drop the last copy of a key, expose a surviving witness in another cohort, or leave the incidence unchanged. The next reference block is withheld until the current result arrives. Even past observations cannot determine the published layout.

A panel now resides on the memory channel determined by its ordinal modulo three. Reordering can trigger a full upload and leave a pinned predecessor on another channel. A retired version remains pinned for three epochs even after re-entry. Per-channel bandwidth peaks are charged before averaging. The memory peak uses each channel’s accumulated debt before taking the maximum. These changes couple lane packing, device placement, retention and query work across publications. All six axes have independent pooled and per-stream limits.

The oracle factors supports within immutable and independently revisable collections. It subtracts the still-owned incidences and accounts for surviving copies separately. A dynamic program selects ordered bands of similarly weighted lanes and panel row counts. Parallel panels in each band have common dimensions and share the load. The stable layer gets more space for precision, while smaller high-turnover layers reduce upload and retention. All costs come from emitted bytes and actual probes. The solver has no workload seeds or future releases.

## Verification

The archived Round 1 report was read before editing. The archive itself is unchanged. The original run saved shell commands in place of a final source snapshot. I recovered the two winning files from 13 successful edits in the recorded command log. The source-only excerpts are in `r2/item_*`, with extraction in `r2/extract.py`. The archived replay passed 28 of 28 checks. `r2/winner-check.py` compares the archived job and replay, excluding timing. All 30 scored frame hashes, metrics, checks and epoch records matched. `r2/winner-proof.json` binds those results to the recovered C++ files. The same files run unchanged under the new driver. To recreate the historical comparison, run `r2/replay` separately before building the current image. Both builds use the same designated tag.

The verifier audits exact cover and actual filter contents independently. It checks every approximate count, assignment and total. The direct harness records complete panel images at build time and injects collisions into returned filters. Eleven edge streams include cross-word labels, short fragments, overlapping ownership, a one-bin withdrawal, duplicate re-entry and an unchanged cohort revision. Three edge streams run again with identical and alternate observations. The six scored families cover related groups, length skew, cross-group mosaics, non-aligned bins with drift, background-heavy queries and larger collections.

A separate five-frame Docker fixture in `r2/ledger.py` runs through the stream reader and C++ auditor. It checks same-channel reorder, cross-channel migration, return before expiry, simultaneous pinned copies and expiration on the fourth transition. `r2/validate-inputs.py` checks the token and query grammar, unchanged bins outside each revised cohort, and equality between the reconstructed snapshots and auditor inputs. Its sixty scored input hashes are distinct. `r2/audit.py` binds these to the grader receipts and recomputes charges, conservation, retention windows, pooled and per-regime decisions using exact fractions and limits read from the contract.

## Frozen Docker results

| Submission | Reward | Checks passed | Regimes over a limit | Verifier seconds |
|---|---:|---:|---:|---:|
| `dev` | 1.0 | 32/32 | 0 | 57.040 |
| `fresh` | 1.0 | 32/32 | 0 | 57.206 |
| `dev-repeat` | 1.0 | 32/32 | 0 | 52.733 |
| `fresh-repeat` | 1.0 | 32/32 | 0 | 52.236 |
| `r1_winner` | 0.0 | 24/32 | 6 | 122.571 |
| `strong_competent_baseline` | 0.0 | 24/32 | 6 | 53.274 |
| `decoupled_or_static` | 0.0 | 22/32 | 6 | 64.053 |
| `standalone_bypass` | 0.0 | 31/32 | 0 | 54.701 |
| `nop` | 0.0 | 2/21 | — | 9.217 |

The strong control implements the same ownership reconciliation and support factoring as the oracle. It sizes sorted panels with an occupancy model and assigns the largest panels first to the least-loaded eligible channel within each cohort. This balances existing panels but cannot divide a large panel across channels. The static control builds one lane per bin and resizes every release. Before its run I replaced its legacy loss-blind expansion cache with the correct expansion shared by the oracle. The bypass independently constructs a filter and matches the oracle’s scored costs. Only the direct kernel check rejects it. The untouched starter fails exactness.

Measured per-regime violations are listed below. Each of the three submissions completed all correctness checks.

| Regime | Round 1 winner | Strong control | Static control |
|---|---|---|---|
| clade_hierarchy | quarantine_peak, transfer | transfer | storage, build_writes, quarantine_peak, transfer |
| ragged_length_skew | quarantine_peak, transfer | quarantine_peak, transfer | storage, build_writes, quarantine_peak, transfer |
| mosaic_cross_clade | quarantine_peak, transfer | transfer | storage, build_writes, quarantine_peak, transfer |
| non_aligned_drift | quarantine_peak, transfer | transfer | storage, build_writes, quarantine_peak, transfer |
| adversarial_query_snr | quarantine_peak, transfer | transfer | storage, build_writes, quarantine_peak, transfer |
| large_scale_metaproteome | quarantine_peak, transfer | quarantine_peak, transfer | storage, build_writes, quarantine_peak, transfer |

| Control means | Storage | Writes | Read traffic | False dispatch | Quarantine | Transfer |
|---|---:|---:|---:|---:|---:|---:|
| r1_winner | 3.999993 | 1.006365 | 14.755489 | 0.091554 | 5.014647 | 1.827732 |
| strong_competent_baseline | 3.464483 | 0.895408 | 12.015041 | 0.202496 | 1.760659 | 0.716834 |
| decoupled_or_static | 6.330845 | 2.000000 | 2.561487 | 0.073694 | 24.704937 | 8.238175 |

## Headroom

After freezing the task, I drew validation offset 632983623. Each pair of independent cold starts reproduced all 30 scored frame hashes on its own seed set. Both sets passed the complete suite. The table gives cost followed by headroom, computed as 100 × (1 − cost / ceiling). Limits are inclusive.

| Axis | Lock | Ceiling | Development | Fresh |
|---|---|---:|---:|---:|
| storage | mean | 4.56 | 3.792431 (16.83%) | 3.807521 (16.50%) |
| storage | worst regime | 4.775 | 3.918389 (17.94%) | 3.960971 (17.05%) |
| build_writes | mean | 1.17 | 0.973835 (16.77%) | 0.978383 (16.38%) |
| build_writes | worst regime | 1.218 | 1.005612 (17.44%) | 1.026615 (15.71%) |
| read_traffic | mean | 20.05 | 16.759377 (16.41%) | 16.759377 (16.41%) |
| read_traffic | worst regime | 20.95 | 17.142857 (18.17%) | 17.142857 (18.17%) |
| false_dispatches | mean | 0.295 | 0.245301 (16.85%) | 0.245929 (16.63%) |
| false_dispatches | worst regime | 0.306 | 0.252073 (17.62%) | 0.254864 (16.71%) |
| quarantine_peak | mean | 1.555 | 1.293608 (16.81%) | 1.312669 (15.58%) |
| quarantine_peak | worst regime | 1.63 | 1.342016 (17.67%) | 1.365062 (16.25%) |
| transfer | mean | 0.54 | 0.448487 (16.95%) | 0.448101 (17.02%) |
| transfer | worst regime | 0.565 | 0.460620 (18.47%) | 0.471738 (16.51%) |

All pooled and individual regime margins fall between 15.58% and 23.91%. The slowest oracle verification took 57.206 s against 720 s (12.59×). The slowest oracle stream took 9.324 s against 100 s (10.73×). These timings include verifier work under shared host load.

## Evidence and handoff

The Round 2 bundle is in tasks under this task ID. The public handoff contains the eleven public digests. The one framing smoke exposes no scored distributions. The hidden MIT notice matches the upstream license. Prior B and C reports describe Round 1. The new task still needs independent Role B review.

Use `r2/run build` and `r2/final-run dev fresh dev-repeat fresh-repeat r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop` to reproduce the main receipts. The runner uses the required task-specific tag, automatic removal, two CPUs, four thread caps, no network and 4096 MiB. The final image build is in `r2/final-build.log`. Each run directory includes the verifier log, results JSON and reward. Earlier pilot logs predate the final ceilings. The task digest in `r2/initial-freeze.log` matches `r2/freeze.log`. The only interim change to the controls was the static cache correction. Run `python3 r2/audit.py` for the independent cross-check. The ledger test and archive replay have separate receipts. Cleanup is recorded in `r2/cleanup.log`.
