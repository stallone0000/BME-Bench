# Live peptide screening contract

## Integration

Work in `/workspace`. Implement the existing C++20 members in `src/mutate.cpp` and `src/hibf_util.cpp`. Helpers and standard headers may go in those files. Each must be a regular file of at most 1 MiB. The verifier builds a clean copy with `g++ -O3 -std=c++20 -Isrc src/main.cpp -o screen`. Both fragments are included in that order in one translation unit. The driver, `engine.hpp` and `scores` are fixed and checked. Local executables, other files and Makefile edits have no effect.

One process serves one stream. Use the existing driver, scoring machinery and filter kernel. Leave the signatures intact.

* `Mutate::mutateSingleSequenceHashes` returns the distinct expanded keys of a single nonempty source token for the given L. Order is free. Direct calls may use different L values.
* `HIBF::partition` receives the current per-bin unions, sorted and distinct. Commit the entire physical layout using only released reference data and past reference state. No layout may depend on observations, even earlier ones. Equal reference histories from a cold start must produce byte-identical layouts.
* `HIBF::multiIndexing` receives those unions, the committed layout and the current observations. Call `buildSingleIBF` exactly once for each committed panel in this invocation, with no extra builds, and use its returned filter for the screen. Emit the result cells and totals. The driver emits the layout.
* The same HIBF object persists. Its driver-owned fields are read-only to your code. `sources[s][b]` is the current sorted distinct key vector for source s and bin b. `refresh` is 0 at initialization and the revised source number thereafter. For s in {1,2}, `cohort[s][b]` is the fixed release group of bin b in feed s. `revision` is 0 initially and the group being revised thereafter. `previous` is the preceding committed layout, initially empty. The initially empty Layout objects in `saved` and `cache` are optional implementation storage and carry no prescribed meaning.

Use only released data, supplied scores and your own computation. No external services, subprocesses, file writes, inspection of the verifier, precomputed answers or extra input. Only the driver consumes stdin. Use deterministic computation and respect the driver and kernel in direct member tests as well as full streams. Direct tests include independent fresh objects, exact expansion checks and instrumentation of filter builds. A direct screen may use any valid layout. If extra collision bits are set in a returned filter, R must reflect them and A must remain exact. Replaying identical input must reproduce all stdout bytes.

The executable runs without privileges. The clean build, the direct member test build, the direct test run and each stream have separate 100 s wall timeouts. The clean build and both types of run have a 2304 MiB address space limit. Direct tests compile the two fragments in the same order against an instrumented header and capture their output in memory. Stream time includes the handshake and checking between epochs. Total stdout per process is limited to 384 MiB. The verifier has 720 s on two CPU cores with 4096 MiB memory. Runtime does not enter the cost formulas.

## Stream and commit protocol

ASCII whitespace separates tokens. Integers on stdin are decimal. All indices start at zero. The first three integers are B (logical bins, 1–512), T (epochs, 1–5) and L (allowed score loss, 4 or 5). Then come two rosters, first for source 1 and then for source 2. Each consists of B integers in bin order, each 0 or 1. These are release cohorts. Each feed has its own roster and either group may be empty. The header and rosters remain fixed. An epoch consists of the following exchanges in order.

1. At epoch zero the driver receives three blocks in source order 0, 1, 2. Each block contains B collection tokens in bin order. At each subsequent epoch the driver receives a source number s (1 or 2), a cohort number c (0 or 1), then a complete B-token block for s. Only tokens b with `cohort[s][b] == c` may change. All other tokens in that block are repeated verbatim. Other blocks persist. Any sequence of revisions is legal, including repeated revisions of the same cohort or unchanged releases. Withdrawn entries have no biological effect on the current screen.
2. The driver emits and flushes the layout. Only then does the verifier send Q (1–2400) followed by Q pairs of an integer D (75–100 percent inclusive) and an observed peptide. No future reference block is available.
3. Emit all results for this epoch. The driver flushes them. The verifier releases the next revision only after receiving these bytes. After T epochs exit successfully with no further output.

A token is either `-` for an empty contribution or one or more nonempty proteins separated by single `*` characters. Source 0 always contains a protein of length at least five in each bin. The current collection is the concatenation of all nonempty contributions in that bin with a single separator between them. Each current collection has 5–24000 characters including separators. At most 1500000 current collection characters and 35000000 distinct (bin, expanded key) pairs occur per epoch. Summed over a stream, the number of such pairs is at most 88000000, counting each epoch separately.

The residue alphabet in digit order is `ACDEFGHIKLMNPQRSTVWY`. Observations have 5–32 residues without separators. Letters are uppercase and distinct, including I and L. No mass, gap, modification or reverse-strand interpretation applies. Every contiguous five-residue window wholly within one sequence is eligible, including the last possible start. A short protein contributes nothing. No padding or crossing separators or source boundaries.

The workload consists of synthetic proteomics collections with substantial shared domains, variable lengths and related groups. Bin order gives no grouping guarantee. Sources may have different relatedness patterns, overlapping content and changing memberships. Observations include matches, uncertainty, repeated records and background. Streams are independent.

## Exact reference semantics

All definitions in this section and the next two apply separately at each epoch. A key is the base-20 integer of a five-residue word with the first residue most significant, using digits 0–19 above. Leading zeroes are significant as residues. The fixed table in `src/scores` has column labels on its first line and a row label followed by signed integer entries on each remaining line. Use the labels, since table order differs from digit order.

The score of reference word u against word v is the sum of the five table entries with row u at that position and column v at the same position. A reference window contributes its original key and every key v whose score is at least the score of u against itself minus L. The boundary is inclusive and L applies to the whole word. Let S[b] be the union over all windows in the current collection of logical bin b, across all three sources. Repetitions in the reference do not add multiplicity. The order of keys returned by the expansion member is free.

The observed words are unexpanded. Every observation and every window position counts separately, including identical sequences, overlapping windows and repeated keys. For peptide q let y be its length minus four. The exact count C[q,b] is the number of its y positions whose key is in S[b]. The final call A[q,b] is one precisely when `100*C[q,b] >= D*y`, otherwise zero. Compare integers without rounding. All qualifying bins count, with no winner selection or tie breaking. No positional collinearity within a reference is required.

## Physical layout

A Layout contains 1–128 panels. A panel p has n[p] rows (1–2000000), h[p] hashes (1–5) and 1–64 active lanes. Each lane j has a nonempty list of distinct logical labels T[j] in 0 through B−1 and a nonempty list of distinct keys K[j] in 0 through 3199999. Orders within lists and the ordering of lanes and panels are free. For every label b and key x, the number of lanes across the entire layout containing both b in T and x in K must equal the indicator that x belongs to S[b]. This condition applies even to words absent from the query batch. The same label or key may occur in multiple lanes subject to that condition. The total index storage charge defined below must not exceed 800000000 bits. No other metadata is accepted.

The supplied `Filter::row(x,i)` in `src/engine.hpp` defines the exact row indices including unsigned 64-bit wrap and final reduction modulo n. Hash indices i range from 0 through h−1. A row is a 64-bit word with bit j for lane j, least significant bit first. That bit is set precisely when at least one key of that lane has that row under at least one of the h indices. Unused bits are zero. A lane fires for x when its bit is set in every row addressed by x. Repeated addresses still incur full cost. Filter state is local to one panel.

At one observed position a bin has approximate evidence if any firing lane lists it. A bin receives at most one count at that position even when multiple lanes fire. Let R[q,b] count positions with this evidence. Always require R at least C. Collisions may increase R but must never alter A. The verifier rebuilds all panels and compares every cell and both totals. It checks the entire reference cover independently.

## Binary output

Repeat the following frame once per epoch. All fields are unsigned 32-bit little-endian integers. No strings, padding, lengths other than those specified, logs or trailing bytes on stdout. Diagnostics may use stderr.

1. `writeLayout` emits the panel count. Each panel consists of n, h and active lane count followed by those lanes in order. A lane consists of label count, labels, key count, keys.
2. Emit Q times B values `R[q,b] + 256*A[q,b]` with q outermost, b innermost.
3. Emit Q row sums of A in query order, followed by B column sums of A in bin order. These are counts, with no percentage scaling. Use `put32` for individual fields.

## Publication and memory retention

The screening appliance has three independent memory channels. Panel p in output order resides on channel `p mod 3` for that epoch. A panel image consists of the contiguous bytes from n through the last key, including all counts and list orders. Panels are immutable. A panel continues exactly when the preceding epoch has the identical image on the same channel. Its ordinal within the channel is immaterial. Duplicate images within an epoch are forbidden. Changing any image byte or moving an image to another channel retires the old allocation and requires a new upload.

Let t[j] and m[j] be the sizes of T[j] and K[j]. The charge P[p] of panel p is `64 n[p] + sum over lanes j in p of (64 + 16 t[j])` bits. This includes full 64-bit rows even for partial panels, a 64-bit descriptor per lane and 16 bits per label. The absolute 800000000-bit bound applies to the sum of active P[p] each epoch. The output certificate itself is excluded.

For channel d at epoch e define the following quantities.

* H[d,e] is the sum of h over active panels on d.
* V[d,e] is the sum of P over active panels on d that did not continue. Initial population counts as an upload but is excluded from the transfer score.
* U[d,e] is the sum of P over panels formerly on d that did not continue into e. Set U[d,e] to zero for e ≤ 0.
* G[d,e] = U[d,e] + U[d,e−1] + U[d,e−2]. Earlier readers pin retired allocations on the original channel throughout the retirement epoch and the next two epochs. Returning an absent image cannot cancel this debt. Each retirement counts independently.

These are accounting rules for the committed index. No physical allocation of retired copies or access to special hardware is required.

## Acceptance

The score is binary. Every build, integration, determinism, stream, layout, cover, filter, result and framing check must pass. Small correctness streams (including repeated releases and withdrawals) carry no numerical cost limits beyond the absolute bounds. Six independent scored regimes each use one five-epoch stream. Each cost must satisfy both its per-regime ceiling and the ceiling on the unweighted arithmetic mean of its six regime values. All limits are inclusive exact decimals. No rounding or tolerance applies.

In each epoch let E be the sum of the sizes of S[b] and W the sum of y over observations. Each lane uses its enclosing panel's h. For every observed window position and every firing lane j whose K[j] lacks the observed key, add t[j] to F. Count this false dispatch before combining evidence, even if another lane supplies a true hit. All sums use the active layout of that epoch unless specified otherwise.

| Cost | Epoch value | Regime reduction (all five epochs unless specified) | Mean maximum | Regime maximum |
|---|---|---|---:|---:|
| Active storage | sum of P[p] / E | arithmetic mean | 4.56 | 4.775 |
| Build writes | sum over lanes of h times m[j], divided by E | arithmetic mean | 1.17 | 1.218 |
| Read traffic | 192 times max over d of H[d,e] / B | arithmetic mean | 20.05 | 20.95 |
| False dispatches | F / (W B) | arithmetic mean | 0.295 | 0.306 |
| Quarantine peak | 3 times max over d of G[d,e] / E | maximum | 1.555 | 1.630 |
| Transfer | 3 times max over d of V[d,e] / E | arithmetic mean over e = 1 through 4 only | 0.540 | 0.565 |

Storage, quarantine and transfer use bits per current incidence. Read traffic, transfer and quarantine charge three times the busiest channel at each epoch. Form each channel’s pinned sum before taking the maximum. Writes count logical bit insertions to materialize a complete current screen, including unchanged panels and already-set bits. Read traffic measures bits per observed position per bin for a full probe regardless of caching. All costs are computed from the actual certificate and observations.
