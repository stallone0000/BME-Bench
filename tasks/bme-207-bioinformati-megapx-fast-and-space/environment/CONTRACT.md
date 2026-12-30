# Batch peptide screening contract

## Integration

The working directory is `/workspace`. Implement the existing C++20 members in `src/mutate.cpp` and `src/hibf_util.cpp`. Helpers and standard headers may go in those files. Each must be a regular file of at most 1 MiB. The verifier builds a clean copy with `g++ -O3 -std=c++20 -Isrc src/main.cpp -o screen`. Both fragments are included in that order in one translation unit. The driver, `engine.hpp` and `scores` are fixed and checked. Local executables, other files and Makefile edits have no effect.

Each process handles one complete batch from standard input. Use the existing driver, scoring machinery and filter kernel. Implement the three members below and leave their signatures intact.

* `Mutate::mutateSingleSequenceHashes` returns the distinct expanded keys of one logical bin.
* `HIBF::partition` receives those vectors in logical bin order. Return a layout for this reference database independent of the queries.
* `HIBF::multiIndexing` receives the bins, that layout and the queries. Execute the screen with `buildSingleIBF` and emit the required results. The driver has already emitted the layout.

Use only batch data, the supplied scores and your own computation. No external services, subprocesses, file writes, inspection of the verifier, precomputed answers or extra input. The executable runs without privileges. Use deterministic computation. The compile and each individual process have a 100 s safety timeout, 2304 MiB address space and 384 MiB output limit. The entire verifier has 600 s on two CPU cores. Time is excluded from the numerical score.

## Sequences and units

ASCII whitespace separates tokens. The first three decimal integers are B (logical reference bins), Q (observed peptides) and L (allowed score loss). Next come B protein collections, one token per bin. The final Q records each contain a decimal integer D in percent and one observed sequence. All indices start at zero in input order. No record identifiers, comments or wrapped sequences occur.

* B is 1–512 and Q is 1–2400. Each collection has 5–24000 characters including separators, and at least one protein of length at least five. There are at most 1500000 collection characters and 35000000 distinct (bin, expanded key) pairs per batch.
* A collection is one or more nonempty proteins separated by single `*` characters. The residue alphabet in digit order is `ACDEFGHIKLMNPQRSTVWY`. Peptides have 5–32 residues with no separators. Letters are uppercase and distinct, including I and L. No mass, gap, modification or reverse-strand interpretation applies.
* L is 4 or 5. D is 75–100 inclusive. Each peptide has its own D. Positions count residues from the N terminus. Every contiguous five-residue window wholly within one sequence is eligible, including the last possible start. There is no padding. A short protein contributes nothing. No window crosses a separator.
* The workload consists of synthetic proteomics panels. Collections can share a large fraction of their domains, with variation both within and between related groups. Input order has no grouping guarantee. Observations include matches, sequence uncertainty and background. There is no time axis or state shared across batches.

## Exact reference semantics

A key is the base-20 integer of a five-residue word with the first residue most significant, using digits 0–19 above. Leading zeroes are significant as residues. The fixed table in `src/scores` has column labels on its first line and a row label followed by signed integer entries on each remaining line. Use the labels, since table order differs from digit order.

The score of reference word u against word v is the sum of the five table entries with row u at that position and column v at the same position. A reference window contributes its original key and every key v whose score is at least the score of u against itself minus L. The boundary is inclusive and L applies to the whole word. Let S[b] be the union over all windows in logical bin b. Repetitions in the reference do not add multiplicity. The order of keys returned by the expansion member is free.

The observed words are unexpanded. Every observation and every window position counts separately, including identical sequences, overlapping windows and repeated keys. For peptide q let y be its length minus four. The exact count C[q,b] is the number of its y positions whose key is in S[b]. The final call A[q,b] is one precisely when `100*C[q,b] >= D*y`, otherwise zero. Compare integers without rounding. All qualifying bins count, with no winner selection or tie breaking. No positional collinearity within a reference is required.

## Physical layout

A Layout contains 1–128 panels. A panel p has n[p] rows (1–2000000), h[p] hashes (1–5) and 1–64 active lanes. Each lane j has a nonempty list of distinct logical labels T[j] in 0 through B−1 and a nonempty list of distinct keys K[j] in 0 through 3199999. Orders within lists and the ordering of lanes and panels are free. For every label b and key x, the number of lanes across the entire layout containing both b in T and x in K must equal the indicator that x belongs to S[b]. This condition applies even to words absent from the query batch. The same label or key may occur in multiple lanes subject to that condition. The total index storage charge defined below must not exceed 800000000 bits. No other metadata is accepted.

The supplied `Filter::row(x,i)` in `src/engine.hpp` defines the exact row indices including unsigned 64-bit wrap and final reduction modulo n. Hash indices i range from 0 through h−1. A row is a 64-bit word with bit j for lane j, least significant bit first. That bit is set precisely when at least one key of that lane has that row under at least one of the h indices. Unused bits are zero. A lane fires for x when its bit is set in every row addressed by x. Repeated addresses still incur full cost. Filter state is local to one panel.

At one observed position a bin has approximate evidence if any firing lane lists it. A bin receives at most one count at that position even when multiple lanes fire. Let R[q,b] count positions with this evidence. Always require R at least C. Collisions may increase R but must never alter A. The verifier rebuilds all panels and compares every cell and both totals. It checks the entire reference cover independently.

## Binary output

All fields are unsigned 32-bit little-endian integers. No strings, padding, lengths other than those specified, logs or trailing bytes on stdout. Diagnostics may use stderr.

1. `writeLayout` emits the panel count. Each panel consists of n, h and active lane count followed by those lanes in order. A lane consists of label count, labels, key count, keys.
2. Emit Q times B values `R[q,b] + 256*A[q,b]` with q outermost, b innermost.
3. Emit Q row sums of A in query order, followed by B column sums of A in bin order. These are counts, with no percentage scaling. Use `put32` for individual fields.

## Acceptance

The score is binary. A build, process, format, cover or result failure scores zero. All six upper bounds must hold both for the arithmetic mean of 12 equally weighted batches and for every individual batch. Limits are inclusive exact decimals. No rounding or tolerance is used.

Let E be the sum of the sizes of S[b] and W the sum of y over observations. Let t[j] and m[j] be the sizes of T[j] and K[j]. Sums over lanes include all active lanes of all panels. Each lane uses its enclosing panel's h. The capacity model charges full 64-bit rows even for partial panels. The layout certificate and result stream are excluded from resident index size.

| Cost | Definition per batch | Mean maximum | Single maximum |
|---|---|---:|---:|
| Storage | (64 times sum of n plus sum of (64 + 16 t[j])) / E, bits per incidence | 2.89 | 3.075 |
| Build writes | sum of h times m[j], divided by E | 0.705 | 0.785 |
| Read traffic | 64 times sum of h over panels, divided by B | 3.80 | 3.90 |
| False dispatches | F / (W B) | 0.210 | 0.217 |
| Peak panel | B times maximum n, divided by E | 3.95 | 4.00 |
| Update fanout | sum of t[j], divided by B | 4.73 | 4.94 |

Storage includes a 64-bit descriptor per lane and 16 bits per label. Build writes count logical bit insertions even if already set. Read traffic measures bits read per position per logical bin for a full screen, regardless of caching. F is the sum of t[j] over all pairs of observed window position and firing lane j for which that position's key is absent from K[j]. This cost applies before combining evidence, even if another lane supplies a true hit. Peak panel measures the largest individual row array relative to 64 times the mean expanded key count per bin. Update fanout counts physical lane references affected by replacing an average logical collection. These are deterministic charges on the submitted layout.
