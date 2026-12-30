# Progressive protein context archive contract

## Integration

One call pair describes a complete family in its given order. This is offline compression. The entire family and calibration key are available before any bytes are due. Numerical replay is strictly causal in serialized token order.

Complete the two function definitions below in place. Keep the literal definition lines and everything above them byte-for-byte unchanged. Keep `core/utils.py` and `core/__init__.py` unchanged. Helpers may follow the definitions or live in new files in the workspace. The judge checks the frozen source, calls these entry points and observes use of the indicated existing methods in each family. Do not mutate caller inputs.

* `core/fim.py` supplies `pack(rows, spans)`. Return two C-contiguous one-dimensional NumPy arrays `ids, positions`, both native int64. Use `core.utils.tokenizer` and the provided `SpanBatch` path including `SegmentBatch.apply` and `SpanBatch.split_sequences` to produce them. The existing batch object's `windows` dictionary maps each raw start index to its list of absolute half-open intervals in the concatenated token array before relocation. Raw starts point to the chain-start token. Tokenize the original rows in order. Pass the flat concatenated raw IDs and one half-open (start, stop) pair per complete raw row in order to the batch call. The mapping must cover the full family, including empty lists for unmasked rows. Use a list of integer pairs for each entry. Across tokenizer calls, present each original row exactly once in order. Use one batch call for the family and one split per row. Use the returned IDs and positions directly, including when a return value changes during integration testing. The batch call must return the full packed family with positions enabled.
* `core/modules.py` supplies `compress(ids, positions, key)`. Return a single Python `bytes` object. Use the provided `calibrate` with these exact inputs, including its `PositionBlock.forward` path. Its returned float64 array defines the signal and all coefficients for this record. The verifier can alter the returned signal in integration checks. This includes changing X within [−7,7], injecting exact integers, permuting B and C components and changing A within (0,1). Archive validity and excursion checks still apply. A change of key or signal that makes the legal decoded ranges disjoint must change the bytes. Identical inputs and calibration must yield identical arrays and bytes, including after intervening calls.

Use ordinary imports from the workspace. The verifier starts a fresh Python 3 process with the workspace on the import path and calls the pair repeatedly. No standard input, standard output, persistent inter-family state, external data, network or GPU. Logs may go to stderr. No alterations to the frozen routines, interpreter, verifier, other processes or their inputs. Native helpers may be precompiled, built at import or compiled on first use within the same time budget. There is no separate build step. Use at most two CPU compute threads. Keep torch.get_num_threads() and any set values of OMP_NUM_THREADS, MKL_NUM_THREADS, TORCH_NUM_THREADS and OPENBLAS_NUM_THREADS at most two. The CPU-only container has 4096 MiB memory and 8192 MiB storage. The verifier allows 580 seconds from the start of its main function through scoring, including imports, runtime builds, integration probes and replay. The driver guards the Python process at 588 seconds and the outer timeout is 600 seconds. The larger of self and child peak RSS reported by getrusage must be at most 3 GiB (3145728 KiB). The implementation period is 3600 seconds.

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

## Refinement bandwidth

Pair p consists of lanes 2p and 2p+1, for p from 0 through 5. The two lanes share a refinement port. For every pair and every live token t, the total number of listed refinements in those two lanes from max(0,t−7) through t inclusive must be at most **two**. A refinement on each lane at one token costs two. The window crosses both tile and chain boundaries. This limit applies to stored offsets regardless of reader mode and is additional to the per-record limit.

## Switching replay

P is the signed nibble alone, so P = floor(Q) even for negative refined samples. The device runs two fixed replay paths and one live path that changes precision. All three use the same archive.

* M contains the token immediately preceding each appended residue. Only appended residues are prediction targets. The first one in each relocated block uses the appended marker's readout.
* K is the union of final live tokens of tiles and final serialized tokens of chains. Include the partial tile and final chain. Count coincidences once.
* The live reader starts in preview mode. Immediately **after** each token in K, toggle the mode once. At a token in M the live reader always uses Q for that token, with no change to the toggle schedule. In symbols, L[t,l] = Q[t,l] if t is in M or the number of k in K with k < t is odd. Otherwise L[t,l] = P[t,l]. The schedule is determined by the supplied packing metadata, available before replay.

U, V and W are the preview, full and live state deviations from uncompressed replay. For lane l, component j in {0,1,2} and pair p, the recurrence is

```
U[t,l,j] = A[t,l,j] * U[t-1,l,j] + B[t,l,j] * (P[t,l] - X[t,l])
V[t,l,j] = A[t,l,j] * V[t-1,l,j] + B[t,l,j] * (Q[t,l] - X[t,l])
W[t,l,j] = A[t,l,j] * W[t-1,l,j] + B[t,l,j] * (L[t,l] - X[t,l])
R[t,l]   = sum over j of C[t,l,j] * W[t,l,j]
Z[t,p]   = 0.985 * Z[t-1,p] + (R[t,2p] + R[t,2p+1]) / sqrt(2)
Y[t,l]   = R[t,l] + 0.65 * Z[t,floor(l/2)]
```

Use float64 with the original calibration coefficients. All states start at zero at index −1. Advance every state at every serialized token, including all special tokens. Switches change the incoming precision only. W always inherits its own previous state. No reader copies or resets state at any boundary. All states must remain finite. Every absolute component of U, V, W and Z must be at most **1.56** at every live token, including in integration and boundary checks.

## Delayed cache reads

Two clocks query pairs of cached values. The preview clock has first index f=27 and fixed state S=U. The full clock has f=35 and S=V. For each clock, count all queries t=f+16i for integers i≥0 with t<N, including special tokens. Each clock observes a fixed reader's retained context and a temporal difference in the live reader. Each snapshot is taken after the indexed token. The two signed errors at a query are

```
D[t,l,j] = W[t-16,l,j]                              if i < 2
         = W[t-16,l,j] - 0.4 * W[t-48,l,j]          if i >= 2
a[t]     = (sum over l,j of C[t,l,j] * S[t-16,l,j]) / sqrt(12)
b[t]     = (sum over l,j of B[t,l,j] * D[t,l,j]) / sqrt(12)
E[t]     = (a[t]^2 + b[t]^2) / 2
```

The older snapshot is the recent snapshot from two queries earlier on that same clock. For example, t=51 uses W[35] alone and t=67 uses W[51] − 0.4 W[19]. Both projections pool all 12 lanes and three components before squaring. Reads are passive and can cross any boundary. Both clocks are nonempty for every scored family.

## Numerical acceptance

Let h[t] start at 4 on the last serialized token of each chain, 1 on the preceding three tokens within that chain (or all preceding tokens if fewer), and 0 elsewhere. Add 0.5 to h[t] at every t in K, once even for a coincident checkpoint. Let G[t] be the sum of squares of the 36 U, 36 V, 36 W and six Z components at t, divided by 114.

Compute these errors separately for each scored family. All means weight the specified entries equally unless given a weight.

| Error | Family measurement | Suite ceiling | Each family ceiling |
|---|---|---:|---:|
| Switch | Sum of (U−W)² + (V−W)² over t in K, lanes and components, divided by 72 times the size of K | 0.00216 | 0.00239 |
| Preview | Mean of E[t] across the preview clock | 1.26e-7 | 1.29e-7 |
| Full | Mean of E[t] across the full clock | 1.26e-7 | 1.29e-7 |
| Shared | Mean of Z² over 6N entries | 0.0607 | 0.0686 |
| Moved | Mean of Y² at t in M across all lanes, denominator 12 times the size of M | 0.0658 | 0.0722 |
| Handoff | Sum of h[t] G[t] divided by the sum of h[t] | 0.0460 | 0.0479 |

The 12 scored families represent 12 distinct input regimes in four groups of three. For each error, the arithmetic mean of the 12 family measurements must be at most the suite ceiling. In each group the maximum of the three family measurements must be at most the each-family ceiling. Thus the same family limit applies everywhere, regardless of regime or family size. There is no rounding, weighting by length or compensation across errors.

Reward is 1 exactly when every numerical, storage, coordinate, integration, repeatability, integrity and resource check passes. Any failure yields 0. The public smoke check exercises the interface and byte count only.
