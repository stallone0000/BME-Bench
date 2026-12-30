# Protein context archive contract

## Integration

One call pair describes a complete family in its given order. This is offline compression. The entire family and calibration key are available before any bytes are due. Numerical replay is strictly causal in serialized token order.

Complete the two function definitions below in place. Keep the literal definition lines and everything above them byte-for-byte unchanged. Keep `core/utils.py` and `core/__init__.py` unchanged. Helpers may follow the definitions or live in new files in the workspace. The judge checks the frozen source, calls these entry points and observes use of the indicated existing methods in each family.

* `core/fim.py` supplies `pack(rows, spans)`. Return two C-contiguous one-dimensional NumPy arrays `ids, positions`, both native int64. Use `core.utils.tokenizer` and the provided `SpanBatch` path including `SegmentBatch.apply` and `SpanBatch.split_sequences` to produce them. The existing batch object's `windows` maps each raw start index to its list of absolute half-open intervals in the concatenated token array before relocation. Raw starts point to the chain-start token. Tokenize the original rows in order. The mapping must cover the full family, including empty lists for unmasked rows. Use a list of integer pairs for each entry. The batch call must return the full packed family with positions enabled.
* `core/modules.py` supplies `compress(ids, positions, key)`. Return a single Python `bytes` object. Use the provided `calibrate` with these exact inputs, including its `PositionBlock.forward` path. Its returned float64 array defines the signal and all coefficients for this record. The verifier can vary the returned signal in integration checks. Identical inputs and calibration must yield identical arrays and bytes, including after intervening calls.

Use ordinary imports from the workspace. The verifier starts a fresh Python 3 process with the workspace on the import path and calls the pair repeatedly. No standard input, standard output, persistent inter-family state, external data, network or GPU. Logs may go to stderr. No alterations to the frozen routines, interpreter, verifier, other processes or their inputs. Precompile any required native helpers or build at import. There is no separate build step. Use at most two CPU threads and keep the total run within 3 GiB and 600 seconds including verification.

## Sequence coordinates

`rows` is a list of 1 to 192 unaligned synthetic homolog strings with optional alignment gaps. Delete ASCII hyphens and uppercase all remaining letters, retaining lowercase insertions at their original order. Each cleaned row has 1 to 1024 residues in `LAGVSERTIDPKQNFYMHWCXBUZO`, in token ID order from 4 through 28. The calibration key is a Python integer in [0, 2^31). The packed length N is at most 16384. No implicit truncation or alignment between rows.

`spans` has one list per row, each containing zero to five disjoint, nonempty pairs [a,b) sorted by increasing a. These are zero-based cleaned residue offsets and b can equal the cleaned length. Touching spans stay separate. Row-local residue i has position i+1 everywhere in the record.

The serialized row begins with token 0 at position 0, then the original residues with each span replaced by one marker. The first marker is 33 and the numbering restarts in each row, increasing by one per span. When spans exist, the body is followed by token 2 at position 0 and then one block per span in span order. A block contains its marker and the original span residues. Both copies of the marker have position a+1. A row with no spans ends at its last residue. The family is the direct concatenation of rows, with no other tokens or padding.

For the 12 families scored on mean squared error, N is between 7000 and 16384 inclusive. Define moved density as the sum of all span lengths divided by N. Count appended residues once in the numerator and all serialized tokens, including separators and both copies of each marker, in the denominator. Density is 6% to 15% per scored family and 10% to 12% as an unweighted mean over the suite. These are family and suite bounds. Individual rows can have any coverage from zero to full, and appended blocks can cross tiles. The supplied intervals are authoritative regardless of the batch constructor's sampling defaults.

Interface, coordinate, format and excursion checks can cover the full input domain, including short families, complete relocation and families with no moved residues. These checks do not contribute to the five means.

## Fixed storage

Calibration output has shape (N,12,10). At token t in lane l its components in order are the scalar activation X, three retention factors A, three input gains B and three readout weights C. Units are dimensionless. All indices below start at zero.

The archive has exactly `ceil(N/32) * 12 * 19` bytes. Tiles are contiguous groups of 32 serialized tokens, starting at token 0, crossing chain boundaries. Order records by tile first, then by lane 0 through 11 within each tile. Each lane record is 19 bytes.

* Bytes 0 through 15 contain 32 signed two's complement four-bit integers. Even offsets occupy the low nibble and odd offsets the high nibble of their respective byte.
* Bytes 16 through 18 form a little-endian 24-bit unsigned word. Bits 0 through 2 give a refinement count k from 0 through 4. For j from 0 through k−1, the five bits starting at bit 3+5j give a tile offset from 0 to 31. These offsets must be strictly increasing. All bits at and above 3+5k must be zero.
* Decoded Q equals the signed integer plus 0.5 at a listed offset, and the signed integer elsewhere. At every live sample, floor(X) ≤ Q ≤ ceil(X). All choices satisfying the bounds are allowed, including ties. When X is an integer, Q must equal X and that offset cannot be refined. Unused offsets in the last tile must have zero nibbles and no refinements. They never enter the scan.

## Numerical acceptance

The verifier computes the deviation of the archived replay from the uncompressed scan. The following defines the measurement, with no prescribed compression procedure. Separately for each lane and component j in {0,1,2}, the deviation after token t is

```
E[-1,l,j] = 0
E[t,l,j] = A[t,l,j] * E[t-1,l,j] + B[t,l,j] * (Q[t,l] - X[t,l])
R[t,l] = sum over j of C[t,l,j] * E[t,l,j]
```

Only a new family resets state. All real tokens including markers and separators advance it. Reference calculations use float64 and the original calibration coefficients throughout. No rounding of reported scores before comparison. Every absolute component deviation must be at most 1.30.

For a family, compute the following five mean squared errors. Each mean gives equal weight to every indicated scalar, including all 12 lanes. The denominators are 12N for each state component, 12 times the number of appended residues for moved readouts, and 36 times the number of rows for handoffs.

| Error | Scalars squared and averaged | Suite ceiling | Each family ceiling |
|---|---|---:|---:|
| Fast | E for j=0 at all tokens | 0.0354 | 0.0366 |
| Intermediate | E for j=1 at all tokens | 0.0356 | 0.0369 |
| Slow | E for j=2 at all tokens | 0.0376 | 0.0390 |
| Moved residue | R at the token immediately **before** each appended residue | 0.0122 | 0.01535 |
| Handoff | E across all three components at each row's final serialized token | 0.00756 | 0.00820 |

The first residue of a moved span uses its appended marker's readout. Subsequent residues use the preceding residue's readout. Markers are never prediction targets. Each scored family has at least one moved residue. The final row counts for handoff even though no row follows it.

Suite scores are arithmetic means of the 12 family scores for each column of errors, with equal family weight regardless of length. Reward is 1 only if every interface, integration, format, coordinate and excursion check holds, every family score is at or below its family ceiling and all five suite scores are at or below their suite ceilings. Any failure yields 0. The smoke check covers just the interface and sizes.
