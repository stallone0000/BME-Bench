# Progressive protein context archive contract

## Integration

One call pair describes a complete family in its given order. This is offline compression. The entire family and calibration key are available before any bytes are due. Numerical replay is strictly causal in serialized token order.

Complete the two function definitions below in place. Keep the literal definition lines and everything above them byte-for-byte unchanged. Keep `core/utils.py` and `core/__init__.py` unchanged. Helpers may follow the definitions or live in new files in the workspace. The judge checks the frozen source, calls these entry points and observes use of the indicated existing methods in each family. Do not mutate caller inputs.

* `core/fim.py` supplies `pack(rows, spans)`. Return two C-contiguous one-dimensional NumPy arrays `ids, positions`, both native int64. Use `core.utils.tokenizer` and the provided `SpanBatch` path including `SegmentBatch.apply` and `SpanBatch.split_sequences` to produce them. The existing batch object's `windows` dictionary maps each raw start index to its list of absolute half-open intervals in the concatenated token array before relocation. Raw starts point to the chain-start token. Tokenize the original rows in order. Pass the flat concatenated raw IDs and one half-open (start, stop) pair per complete raw row in order to the batch call. The mapping must cover the full family, including empty lists for unmasked rows. Use a list of integer pairs for each entry. Across tokenizer calls, present each original row exactly once in order. Use one batch call for the family and one split per row. Use the returned IDs and positions directly, including when a return value changes during integration testing. The batch call must return the full packed family with positions enabled.
* `core/modules.py` supplies `compress(ids, positions, key)`. Return a single Python `bytes` object. Use the provided `calibrate` with these exact inputs, including its `PositionBlock.forward` path. Its returned float64 array defines the signal and all coefficients for this record. The verifier can alter the returned signal in integration checks. This includes changing X within [−7,7], injecting exact integers, permuting B and C components and changing A within (0,1). Archive validity and excursion checks still apply. A change of key or signal that makes the legal decoded ranges disjoint must change the bytes. Identical inputs and calibration must yield identical arrays and bytes, including after intervening calls.

Use ordinary imports from the workspace. The verifier starts a fresh Python 3 process with the workspace on the import path and calls the pair repeatedly. No standard input, standard output, persistent inter-family state, external data, network or GPU. Logs may go to stderr. No alterations to the frozen routines, interpreter, verifier, other processes or their inputs. Precompile any required native helpers or build at import. There is no separate build step. Use at most two CPU compute threads. The CPU-only container has 4096 MiB memory and 8192 MiB storage. The verifier allows 580 seconds from the start of its main function through scoring, including imports, builds during import, integration probes and replay. The outer timeout is 600 seconds. The larger of self and child peak RSS reported by getrusage must be at most 3 GiB (3145728 KiB). The implementation period is 3600 seconds.

## Sequence coordinates

`rows` is a list of 1 to 192 unaligned synthetic homolog strings with optional alignment gaps. Delete ASCII hyphens and uppercase all remaining letters, retaining lowercase insertions at their original order. Each cleaned row has 1 to 1024 residues in `LAGVSERTIDPKQNFYMHWCXBUZO`, in token ID order from 4 through 28. The calibration key is a Python integer in [0, 2^31). The packed length N is at most 16384. No implicit truncation or alignment between rows.

`spans` has one list per row, each containing zero to five disjoint, nonempty pairs [a,b) sorted by increasing a. These are zero-based cleaned residue offsets and b can equal the cleaned length. Touching spans stay separate. Row-local residue i has position i+1 everywhere in the record.

The serialized row begins with token 0 at position 0, then the original residues with each span replaced by one marker. The first marker is 33 and the numbering restarts in each row, increasing by one per span. When spans exist, the body is followed by token 2 at position 0 and then one block per span in span order. A block contains its marker and the original span residues. Both copies of the marker have position a+1. A row with no spans ends at its last residue. The family is the direct concatenation of rows, with no other tokens or padding.

For the 12 families scored on mean squared error, N is between 7000 and 16384 inclusive. Define moved density as the sum of all span lengths divided by N. Count appended residues once in the numerator and all serialized tokens, including separators and both copies of each marker, in the denominator. Density is 6% to 15% per scored family and 10% to 12% as an unweighted mean over the suite. These are family and suite bounds. Individual rows can have any coverage from zero to full, and appended blocks can cross tiles. The supplied intervals are authoritative regardless of the batch constructor's sampling defaults.

Interface, coordinate, format and excursion checks can cover the full input domain, including short families, complete relocation and families with no moved residues. The scored families use unmodified calibration. These other checks do not contribute to the six means.

## Fixed storage

Calibration output has shape (N,12,10). At token t in lane l its components in order are the scalar activation X, three retention factors A, three input gains B and three readout weights C. Units are dimensionless. All indices below start at zero.

There is only one archive. The preview reader has access to the nibbles alone. The full reader also uses the refinement words. The archive has exactly `ceil(N/32) * 12 * 19` bytes. Tiles are contiguous groups of 32 serialized tokens, starting at token 0, crossing chain boundaries. Order records by tile first, then by lane 0 through 11 within each tile. Each lane record is 19 bytes.

* Bytes 0 through 15 contain 32 signed two's complement four-bit integers. Even offsets occupy the low nibble and odd offsets the high nibble of their respective byte.
* Bytes 16 through 18 form a little-endian 24-bit unsigned word. Bits 0 through 2 give a refinement count k from 0 through 4. For j from 0 through k−1, the five bits starting at bit 3+5j give a tile offset from 0 to 31. These offsets must be strictly increasing. All bits at and above 3+5k must be zero.
* Decoded Q equals the signed integer plus 0.5 at a listed offset, and the signed integer elsewhere. At every live sample, floor(X) ≤ Q ≤ ceil(X). All choices satisfying the bounds are allowed, including ties. When X is an integer, Q must equal X and that offset cannot be refined. Unused offsets in the last tile must have zero nibbles and no refinements. They never enter the scan.

## Two precisions and a shared recurrent block

The preview value P is the signed nibble alone, so P = floor(Q) even for negative refined samples. Both readers start at the beginning of the family. For lane l and component j in {0,1,2}, let U and V be the preview and full state deviations from uncompressed replay. Pair p consists of lanes 2p and 2p+1, for p from 0 through 5. Z is the downstream state deviation of that pair in the full reader. All initial values U[−1], V[−1] and Z[−1] are zero.

```
U[t,l,j] = A[t,l,j] * U[t-1,l,j] + B[t,l,j] * (P[t,l] - X[t,l])
V[t,l,j] = A[t,l,j] * V[t-1,l,j] + B[t,l,j] * (Q[t,l] - X[t,l])
R[t,l]   = sum over j of C[t,l,j] * V[t,l,j]
Z[t,p]   = 0.985 * Z[t-1,p] + (R[t,2p] + R[t,2p+1]) / sqrt(2)
Y[t,l]   = R[t,l] + 0.65 * Z[t,floor(l/2)]
```

Use float64 with the original calibration coefficients. Advance every state at every serialized token, including all special tokens. No tile, marker, checkpoint or chain boundary resets any state. The two readers run in parallel for measurement. Switching cost is measured by their state discrepancy at a checkpoint. It does not overwrite either state. All states must remain finite. Every absolute component of U, V and Z must be at most 1.56 throughout every replay. Scores are compared before rounding.

## Numerical acceptance

Each reader keeps a delayed state cache. The preview reader queries it at token indices in Dp = {27, 43, 59, …} ∩ [0, N). The full reader queries it at Dq = {35, 51, 67, …} ∩ [0, N). These are absolute, zero-based indices on the same serialized clock as the recurrence. For example, the first preview query uses the state **after** token 11 and the weights of token 27. The cache monitor stores one scalar per query. It projects each lane separately and pools the twelve signed results with unit-norm weights. The two scalar errors, each defined only on its own clock, are

```
Dp error[t] = (sum over l,j of C[t,l,j] * U[t-16,l,j]) / sqrt(12)
Dq error[t] = (sum over l,j of C[t,l,j] * V[t-16,l,j]) / sqrt(12)
```

The sum includes all 12 lanes and all three components. Square only after pooling. The read is passive. It can cross any boundary, including a chain start. Do not add Z or the current innovation to either cached read. Count every scheduled query, including queries on special tokens. No queries are generated by padding. Both sets are nonempty in every scored family.

Let M contain the token immediately preceding each appended residue. The first residue of a relocated block uses its appended marker's readout. Only the residues are prediction targets. Let K be the union of final live tokens of tiles and final serialized tokens of chains. Count a coincident checkpoint once. Include the final chain and partial tile.

For handoff, the last serialized token in each chain has weight h=4, the preceding three tokens within that chain (or all preceding tokens if fewer) have h=1 and all others have h=0. At each t let G[t] be the sum of the squares of all 36 U, 36 V and six Z components at t, divided by 78.

Compute these six errors separately for each scored family. Means weight every specified scalar equally unless given a weight.

| Error | Family measurement | Suite ceiling | Each family ceiling |
|---|---|---:|---:|
| Switch | Mean of (U − V)² at t in K over all lanes and components, denominator 36 times the size of K | 0.00363 | 0.00433 |
| Preview | Mean squared Dp error across preview queries, denominator the size of Dp | 1.29e-13 | 1.33e-13 |
| Full | Mean squared Dq error across full queries, denominator the size of Dq | 1.30e-13 | 1.34e-13 |
| Shared | Mean of Z² over 6N entries | 0.0492 | 0.0547 |
| Moved | Mean of Y² at t in M across all lanes, denominator 12 times the size of M | 0.0608 | 0.0635 |
| Handoff | Sum of h[t] G[t] divided by the sum of h[t] | 0.0499 | 0.0526 |

The 12 scored families represent 12 distinct input regimes in four groups of three. For each error, the arithmetic mean of the 12 family measurements must be at most the suite ceiling. In each group the maximum of the three family measurements must be at most the each-family ceiling. Thus the same family limit applies everywhere, regardless of regime or family size. There is no rounding, weighting by length or compensation across errors.

Reward is 1 exactly when every numerical, storage, coordinate, integration, repeatability, integrity and resource check passes. Any failure yields 0. The public smoke check exercises the interface and byte count only.
