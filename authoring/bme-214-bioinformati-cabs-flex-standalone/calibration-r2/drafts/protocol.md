## Pulse, capture and relaxation

The assay is a specified coarse-grained model. Its steps are separate from the sampling process. Evaluate it independently on the full input and the archive. Use all columns of bias and rows of C for the full input. For the archive use the corresponding columns and rows at ids, in returned order. No state outside the current ensemble is available for relaxation.

Let p be base or u divided by its own sum. All replicas mix. The normalized feed has two rows m[0]=p and m[1]=0 initially. Row 0 denotes untagged material and row 1 tagged material. Define

    c[f] = sum_b C[f,b]
    K[f,g] = exp(−sum_b |C[f,b]−C[g,b]| / (0.65 N))

Use every contact column including constant ones. Run rows s=0,...,S−1 in order twice, carrying both channels across the pass boundary. Pass one has recovery α=0.35 and dwell factor τ=0.45. Pass two has α=0.48 and τ=0.90. At stage l=0,...,2S−1 let s=l mod S. Perform all three steps in order, including at the last stage.

**Pulse.** The probe has the selectivity of the next row, wrapping within the pass. Label transfer is irreversible.

    b = bias[s]
    v = bias[(s+1) mod S]
    rate[f] = 0.8 exp(−c[f]/N) v[f]/(1+v[f])
    t[f] = m[0,f] (1−exp(−rate[f]))
    a[0,f] = m[0,f]−t[f]
    a[1,f] = m[1,f]+t[f]

**Capture.** Both channels compete at a common activity. The natural log activity L[l] is the unique finite solution of the balance below. Index q ranges over 0 and 1.

    B[0,f] = b[f]
    B[1,f] = 3 sqrt(b[f])
    h[q,f] = exp(L[l]) B[q,f] / (1 + exp(L[l]) B[q,f])
    sum_{q,f} a[q,f] h[q,f] = α
    U[l,q,f] = a[q,f] h[q,f] / α
    d[q,f] = a[q,f] (1−h[q,f]) / (1−α)

U[l] is the normalized collection. Its absolute mass is α times the incoming mass and it leaves permanently. The remaining fraction 1−α continues with normalized distribution d.

**Relaxation.** Use the initial p throughout. Apply the following transition to each free channel without mixing the two tags.

    P[f,g] = τ K[f,g] p[g]                         for g ≠ f
    P[f,f] = 1−sum_{g ≠ f} P[f,g]
    m_next[q,g] = sum_f d[q,f] P[f,g]

This preserves each free channel's mass and satisfies p[f] P[f,g] = p[g] P[g,f]. Replace m with m_next. After the final relaxation set U[2S]=m.

For each collection and the final residue, l=0,...,2S, the tagged fraction Y and conditional structural rows W are

    Y[l] = sum_f U[l,1,f]
    W[2l+q,f] = U[l,q,f] / sum_g U[l,q,g]

The driver calls `fractions(weights, bias, contacts)` with the archive arrays to obtain W, L and Y. It uses 4S+2 structural rows, alternating untagged then tagged. The optional contact-free call is an untreated reference only. It uses the same recoveries and untagged capture law without pulses or relaxation, returning one normalized row per collection and residue and the log activities. It is unscored.

