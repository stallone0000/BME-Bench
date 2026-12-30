from pathlib import Path
a=Path(__file__).resolve().parents[1]
base=a.parents[1]
t=base/'tasks'/a.name
s=(base/'easy-pool'/(a.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('Causal two-context atlas transfer','Causal transfer with delayed chamber measurements')
s=s.replace('The entire check has 600 seconds, two CPUs and a peak process RSS limit of 3072 MiB including the evaluator.', 'The worker has two CPUs. Its main routine including imports of submission modules, data generation, all checks and scoring must complete within 580 seconds. The outer timeout is 600 seconds. Peak process RSS including the evaluator must be ≤ 3072 MiB.')
s=s.replace('one to eight hidden rows','one to eight hidden rows').replace('Number of shifted columns per true context','Number of shifted columns per pure program')
s=s.replace('Fractions retained by two successive stages','Retention fractions for the two stages in exposure state 0')
s=s.replace('| query |','''| programs | (3,d,d) | Signed reassignments for the returning context |
| bias, drive | (3,3), (3,t,r) | Exposure transition logits and binding sensitivities |
| alternate | (2,n,2) | Retention fractions for exposure states 1 and 2 in that order |
| tap_shift | (n,3) | Upstream offset in RNA order at acquisition |
| scale, rho | (n,), (n,) | Positive upstream noise scale and signed correlation strictly between −1 and 1, both at acquisition |
| echo | (n,3) | Upstream records arriving now in their original RNA order |
| query |''')
i=s.index('For each stream draw')
j=s.index('For each paired profile',i)
s=s[:i]+'''The initial program of each context is drawn independently. Each is a vector with exactly k nonzero entries, each ±1. Its probability among these vectors is proportional to exp(−0.5 times `transfer.penalty(case,z)`). For D = direction times z columnwise, the penalty is the sum of precision times D² over entries plus smooth times trace(D L Dᵀ). L is the supplied normalized graph of the symmetric TF–RE adjacency with upper right block motifᵀ and zero diagonal blocks. Each side of the combinatorial Laplacian is scaled by the diagonal of (degree + 1e−12)^(−1/2). Isolated nodes contribute zero. The contexts may overlap or coincide.

### Exposure and program history

Let Z[e] be the pure program entering on release e. Releases 0 and 1 use the respective initial draws. Their exposure states m[0] and m[1] are both 0. Ignore programs, drive and bias on those releases. At each e ≥ 2, the returning context still has program z = Z[e−2] immediately before exposure. Let B(z) be its t by r binding matrix. For W = w + D, normalize each column by its Euclidean norm plus 1e−6 times the mean column norm. B is the matrix of inner products of normalized TF columns with normalized RE columns, as in `edges.network`. Mean column norm is positive throughout the admissible domain.

The exposure state m[e] is drawn once for the whole release. For j in {0,1,2} its conditional probability is exp(l[j]) divided by the sum of exp(l) over the three states, where

    l[j] = bias[m[e−1],j] + sum over a,b of drive[j,a,b] B(z)[a,b].
    Z[e] = programs[m[e]] @ z.

The previous exposure is from the immediately preceding release across contexts. Each programs matrix has one ±1 per row and column and zeros elsewhere. TF and RE blocks stay separate. State 0 has the identity matrix. Different states can give identical programs. This synthetic calibration represents redistribution and reversal of regulatory effects. Only new material changes. An older cohort i continues to carry Z[i] even after another exposure of its context. The initial penalty applies only to the initial draws.

### Profiles and registration

'''+s[j:]
i=s.index('In this synthetic assay')
j=s.index('## Outputs',i)
s=s[:i]+'''### Transport and paired readout

The two stages contain fractions H and O over the six release cohorts in order. Initially H = O = (1,0,0,0,0,0). At triplet g of release e, take (a,b) from retain[g] for m[e] = 0 or alternate[m[e]−1,g] otherwise. With unit vector u_e at e, update in acquisition order across all release boundaries

    H ← a H + (1−a) u_e
    O ← b O + (1−b) H

Use the updated H on the second line. Both populations are nonnegative with total mass one. For each slot, X concatenates the TF row and the paired RE row. F[i] is the three-vector of f evaluated with Z[i] on this triplet's three X rows. Both stages use the same current profiles for all i ≤ e. Mixing is linear in normalized response units. Features and weights remain specific to the profile and program respectively.

At this triplet draw a shared damage multiplier q, equal to 16 with probability burst and 1 otherwise. Given q draw two independent three-vectors U,V from the centered Gaussian with covariance q cov[g]. The outlet measurement y and the upstream measurement A are

    y[g] = sum_i O[i] F[i] + S shift[g] + U
    A    = sum_i H[i] F[i] + S tap_shift[g]
           + scale[g] (rho[g] U + sqrt(1−rho[g]²) V).

The sums include i = 0 through e. A is recorded at the same acquisition as y[g]. Index all triplets across the stream consecutively starting at 0. At global index j, echo[g] is the original A from j−2, or an all-zero placeholder for j < 2. The delay crosses releases and preserves the original slot order. All parameters and latent states in A refer to its original acquisition. There is no final flush. The commitment follows the last arrival of this release. Damage and Gaussian innovations are independent across triplets. Conditional on the supplied calibrations, draws are independent except for the dependencies above. Future calibrations are unavailable.

'''+s[j:]
s=s.replace('pure incoming context at this release','pure incoming Z[epoch] at this release').replace('of z_source','of Z[epoch]').replace('896 streams','1,280 streams').replace('at z.','at z.').replace('The worker converts','Interface checks may exercise the stated shape and parameter boundaries with arbitrary finite observations. The worker converts')
s=s.replace('The supplied model and binding functions','Ignore fields specified as unused within that same tolerance. The supplied model and binding functions')
(t/'environment/CONTRACT.md').write_text(s)
