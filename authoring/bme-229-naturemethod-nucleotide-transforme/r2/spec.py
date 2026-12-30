from adapt_paths import *
s=get('environment/CONTRACT.md').replace('# Rolling cache contract','# Rolling cache and interval evidence contract')
s=s.replace('Rows and error are float64.', '''Rows and error are float64. Additional history fields are the previous committed interval evidence `trace` [4,K,4], previous `bias` [2,3,K] (both float64), `pinned` [K] and `busy` [5] (both bool). The K dimension always follows previous ids. The last dimension of busy indexes banks from zero.''')
s=s.replace('Bias can be replaced in full each epoch.', '''
### Coefficient commitments

Each bank has one address write port. After initial fill, at most one admission per bank is allowed at any one transition. The following two hardware commitments operate together.

* Initial fill leaves all pinned and busy flags false. At the end of each subsequent call, busy is true exactly for banks that received an admission in **that call**. This replaces all previous busy flags.
* Every post-fill admission pins the admitted position until eviction. At commitment a retained position keeps its previous pinned flag. A new position receives true. No pinned flag transfers from an evictee to another position.
* For a retained position i at current offset j and previous offset r, if history.pinned[r] **or** history.busy[i % 5] is true, require exact numeric equality of bias[1,:,j] to history.bias[1,:,r]. This applies even when the token changes. An admission does not lock any other coefficients in its own call. The busy flag restricts retained positions in the next call only. Eviction is permitted even for pinned positions and in busy banks.
* New positions always have free coefficients on entry. All first-block coefficients and any second-block coefficients outside these commitments may change freely within the submission bounds. Commit the entire returned bias tensor after each call. The restrictions are on coefficients themselves, including their absolute offsets.''')
s=s.replace('M [2,4,3,N,4]', 'M [2,4,3,N,4]')
s=s.replace('Let E, L and A be deployed minus dense differences of Z, Y and M respectively. Commit E as history.error.', '''For interval evidence let F be the [N,4] membership matrix. Let P be the second block's attention probabilities [4,3,N,S] where S is N for dense and K for deployed. Define the first-block trace C[v,i,:] as the arithmetic mean of M[0,v,:,i,:] over the three heads. The residual branch and the attention branch contribute equally to the interval evidence of a key.

* Dense evidence uses all positions i in order and D[v,i,:] = C[v,i,:] from dense replay.
* In deployed replay set D[v,j,:] to history.trace[v,r,:] exactly when B[v,j] reuses history.rows[v,r]. Otherwise use C[v,ids[j],:] from the current deployed replay. Commit D as history.trace. Token refresh, coefficient locks and row reuse follow their own rules. The old trace remains valid even when its original source keys leave the cache.
* In each replay define Q[v,h,q,:] = sum over offsets j of P[v,h,q,j] times (F[i,:] + D[v,j,:]) / 2, where i = j in dense and i = ids[j] in deployed. This is a two-block attention rollout through the residual and attention paths of the first block. It is a measurement only and does not change embeddings or logits.

Let E and L be deployed minus dense differences of Z and Y. Let A [3,4,3,N,4] be the deployed minus dense difference of the stack (M[0], M[1], Q) in this order. Commit E as history.error.''')
s=s.replace('Mean of A over all four views and queries, separately for each block, head and interval [2,3,4].','Mean of A over all four views and queries, separately for planes 0 and 2, each head and each interval [2,3,4]. These are first-block direct mass and second-block rollout mass. Plane 1 enters the fidelity metric only.')
s=s.replace('Occupancy is RMS(A).','Occupancy is RMS(A) across all three planes.')
s=s.replace('Calls share a process.', 'Calls share a process. The workload includes the smoke panel, 96 scored calls and three interleaved repeats of scored calls. The repeats use the original inputs and do not advance any scan.')
s=s.replace('No other files as inputs or outputs','No other files as inputs or outputs')
s=s.replace('admissions already spent. An index surviving at a different sorted offset still counts as retained. \n','admissions already spent. An index surviving at a different sorted offset still counts as retained.\n')
put('environment/CONTRACT.md',s)
s=get('instruction.md').replace('A change in one batch can affect all later batches.', '''Each cached row carries interval evidence from the time it was written. Address writes also restrict subsequent changes to attention coefficients. The system must preserve both the encoder response and the paths by which attention reaches annotated intervals.''')
put('instruction.md',s)
