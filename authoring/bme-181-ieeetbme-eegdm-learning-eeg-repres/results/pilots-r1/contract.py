from pathlib import Path
p=Path('CONTRACT.md')
s=p.read_text().replace('The full verifier has 600 seconds.', '''The full verifier has 900 seconds. Memory is the sum of peak resident sizes of the two workers and verifier, capped at 3072 MiB. The verifier sets OpenBLAS, MKL and OpenMP to one thread each. A worker response must arrive within 45 seconds after the request is written. Do not launch other processes.''')
s=s.replace('Calls must be deterministic functions of their arguments.', 'Calls must be deterministic functions of their arguments. Repeated outputs must match within 1e-12 maximum absolute difference, even after unrelated calls.')
s=s.replace('One record comprises P=30','A scored record comprises P=30').replace('The smoke check uses fewer patches.', 'Interface and calibration records may have any 2 ≤ P ≤ 30.')
s=s.replace('* `prior[4,D,D]` contains positive definite covariances. Given the paths, each patch has an independent source vector s[p] distributed as N(0,prior[a]). No labels or paths are observed.', '''* Renewal means expiry and reinitialization, even if the new label equals the old one. Probability tables may have zeros. No paths, labels, or remaining lengths are observed.

## Polarity and continuous state

A binary relay e affects the neural lead bank. Its initial distribution is `relay[4,4,2]` indexed by [a,b,:]. At every **contact** renewal, after drawing the new contact label B', toggle e with probability `flip[4,4,4]` indexed by [old a,old b,B']. Otherwise e stays fixed. This rule also holds when both clocks expire. A neural-only renewal leaves e unchanged. Given the initial labels, the initial relay and the two lengths are independent.

An activity episode starts at patch zero and at every patch immediately after either or both clocks expire. Age is zero at its start and increases by one per uninterrupted boundary. The age cannot exceed four. The relay follows its own rule across episodes. A reset erases the previous continuous state, including when the contact label repeats.

The standardized joint state h[p] has 16 components. At an episode start draw a fresh N(0,I₁₆). If neither clock expires after p, let k be the age at p and A = `drift[a,b,k]` from `drift[4,4,4,16,16]`. Then

    h[p+1] = A h[p] + ξ[p],     ξ[p] ~ N(0, I₁₆ − A Aᵀ).

All singular values of A are below one. Innovation draws are conditionally independent given the clocks, independent of resets, relay and measurement noises. A can mix neural and artifact components in both directions. Nothing resets at a missing sample or patch. No observation of h is supplied.

`prior[4,D,D]` contains positive definite neural covariances. Let Cₐ be the lower triangular Cholesky factor with positive diagonal satisfying Cₐ Cₐᵀ = prior[a]. The source s[p] is Cₐ times the first D components of h[p]. The artifact vector u[p] consists of the last R components of h[p].''')
s=s.replace('The neural signal is `gain[v]`','The neural signal is `(-1)**e * gain[v]`').replace('and u[p] a fresh standard normal R-vector **shared**','and u[p] from the continuous state **shared**').replace('Neither delay nor gain applies to the artifact.', 'The artifact enters after the relay, delay and gain. None of those three applies to it.')
s=s.replace('Entire electrodes may be missing.', 'Entire electrodes and all views of a patch may be missing. Pattern 3 always has an all-false mask. Each scored record contains at least one such patch. Patterns 0 through 2 retain at least one observation each.')
s=s.replace('The conditioning observations for all outputs are the same record\'s source views and noisy target.', 'The conditioning observations for all outputs are the same record\'s source views and noisy target given spec and t. The desired m is the conditional expectation of s. S and L are central moments about these conditional expectations.')
s=s.replace('## Acceptance', '''* Separate calibration records test the absolute accuracy of m, S, L and H. Each must agree with the corresponding true conditional moment or probability under the stated model within 0.00002 maximum absolute entrywise error. There are four such tests with P = 4, 6, 7 and 30. These records can include sparse probability tables, repeated labels and sparse observations. They do not contribute to the six losses. Other unscored interface checks include interleaved calls, dropped electrodes and reuse with changed x and t. The same hard checks apply except that perturbation checks use scored records only.

## Acceptance''')
s=s.replace('48 independent','20 independent').replace('The following are per-record losses. Average records equally within each regime, then average regime means equally.', 'The following are per-record quantities. For each regime average the 20 values for each quantity. Take the square root of each such average except Uncertainty, which stays on its original scale. These are the six regime scores. The pooled score for each metric is the arithmetic mean of its twelve regime scores.')
s=s.replace('Every pooled mean and every individual regime mean','Every pooled score and every individual regime score')
s=s.replace('3. **Noise** is mean squared error of eps against (x-sqrt(q) z)/sqrt(1-q) over all target coordinates.', '3. **Gap** is the Voltage quantity restricted to patches with pattern 3, averaging all their electrodes and samples within the record.')
p.write_text(s)
