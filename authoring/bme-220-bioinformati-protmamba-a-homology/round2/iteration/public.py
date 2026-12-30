from pathlib import Path
a=Path(__file__).resolve().parents[2]
n=a.name
t=a.parents[2]/'tasks'/n
old=a.parents[2]/'easy-pool'/(n+'__round-1')
p='environment/CONTRACT.md'
s=(old/p).read_text().replace('Precompile any required native helpers or build at import.', 'Native helpers may be precompiled, built at import or compiled on first use within the same time budget.').replace('Use at most two CPU compute threads.', 'Use at most two CPU compute threads. Keep torch.get_num_threads() and any set values of OMP_NUM_THREADS, MKL_NUM_THREADS, TORCH_NUM_THREADS and OPENBLAS_NUM_THREADS at most two.').replace('The outer timeout is 600 seconds.', 'The driver guards the Python process at 588 seconds and the outer timeout is 600 seconds.').replace('builds during import','runtime builds').replace('throughout every replay','throughout every replay')
s=s[:s.index('## Two precisions')]+'''## Refinement bandwidth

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
| Switch | Sum of (U−W)² + (V−W)² over t in K, lanes and components, divided by 72 times the size of K | @1 | @2 |
| Preview | Mean of E[t] across the preview clock | @3 | @4 |
| Full | Mean of E[t] across the full clock | @5 | @6 |
| Shared | Mean of Z² over 6N entries | @7 | @8 |
| Moved | Mean of Y² at t in M across all lanes, denominator 12 times the size of M | @9 | @a |
| Handoff | Sum of h[t] G[t] divided by the sum of h[t] | @b | @c |

'''+s[s.index('The 12 scored families represent'):]
(t/p).write_text(s)
(t/'instruction.md').write_text('''# Switching replay of long protein contexts

A laboratory stores a single low-bit activation archive for each family of unaligned protein sequences. Two readers replay it at fixed precisions. A live reader switches precision at storage and chain boundaries and requests full precision before relocated residues. Its retained state drives a second recurrent block. Pairs of channels share a bandwidth-limited refinement port. Staggered cache queries measure both fixed-reader context and changes in live context across time.

Complete the sequence packer and activation compressor under `/workspace/core`. The verifier reconstructs all three trajectories from your bytes on synthetic inputs.

Read `/workspace/CONTRACT.md` for interfaces, storage, numerical requirements and resource limits. Work offline on CPU. You may add native code and helpers. Leave the implementation ready to import. Run `python3 smoke.py` from `/workspace` for a small interface check.
''')
