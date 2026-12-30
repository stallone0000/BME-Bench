from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('Restrained trajectory ensemble contract','Calibrated trajectory ensemble contract')
s=s.replace('for 24 cases replayed in reverse relative order.', 'for 24 scored cases replayed in reverse relative order, with the same RSS and output bounds. Both times include process startup through exit. A separate dispatch probe has 45 seconds including imports and must pass through mass, bonds and the returned arrays unchanged.')
s=s.replace('The evaluation has four timing regimes of 768 independent cases each, shuffled together. Neither order nor group supplies additional evidence.', 'The main worker receives 20 reference checks with calibrated measurements and four unlabelled acquisition regimes of 1,280 drifted scans each. The drifted scans are shuffled together. All evidence for one scan is contained in its case.')
s=s.replace('Noisy endpoint positions','Recorded endpoint positions').replace('Positive noisy type fractions','Positive recorded type fractions')
i=s.index('\n\nWrite x')
s=s[:i]+'''
| load | N,9 or N,0 | Dimensionless detector loads in [−1,1], eight standards then the specimen |
| standard | N,8,16 or N,0,16 | Reference readings after subtraction of known standard values |
| noise | same as standard | Nominal standard deviations, zero for missing readings |'''+s[i:]
s=s.replace('## Conditional law','''## Instrument and estimation target

There are two time axes. Row i is the acquisition order of the endpoint scan. Epoch e describes the molecule's prior history. The detector response changes with i. It does not change the molecular trajectory.

Let O and Q be the unrecorded calibrated position and type measurements defined below. On the 20 reference checks all three standard-related arrays have an empty second dimension and obs = O, simplex = Q. On drifted scans N ≥ 7 and the instrument has a hidden 16-vector response D(i,z) at load z. Within each contiguous operating interval [a,b) the response is

    D(i,z) = level + (i − (a+b−1)/2) trend + z sensitivity.

One to three intervals of at least three rows cover the scan without gaps. The interval boundaries are common to all 16 channels. All coefficients can change abruptly at a boundary. The first three components are offsets in normalized position units. The remaining 13 are natural-log gains in type index order. For z = load[i,8] and d = D(i,z),

    obs[i] = O[i] + d[:3]
    simplex[i,k] = Q[i,k] exp(d[3+k]) / sum_j Q[i,j] exp(d[3+j]).

Each standard j in 0 through 7 measures D(i,load[i,j]) plus centered noise. Where noise[i,j,k] is positive, the nominal error is Gaussian with that standard deviation. Intermittent contamination inflates the standard deviation twelvefold, either for individual entries or for an entire standard. The two events do not compound. Missing entries have both noise and standard set to zero. Errors are independent conditional on the states and contamination flags. Standards and instrument changes carry no direct molecular information. Restraints, readout, times, geometry and pocket data are unaffected.

For scale, across regimes the zero-centered Gaussian coefficient standard deviations for level, trend and sensitivity are respectively 0.78, 0.06–0.14 and 0.48–0.65 in position channels and 3.5 times these in log gains. Missingness rates are 8–18%, individual contamination rates 3–7% and whole-standard contamination rates 2.5–5%. These are sampling rates, not per-scan quotas. The four scored populations pair early dwell with gradual drift, balanced dwell with a reset, late dwell with strong thermal drift, and split dwell with more dropout. Their exact mixtures, breakpoints, flags, coefficients and calibrated readings are withheld. No distribution over operating intervals is required to define the score.

The target is the posterior **given the calibrated measurements O and Q**, the measured restraints and the readout. The hidden reference uses the actual pre-drift readings of that scan. It does not use the sampled true assignment as a target. Drifted scans are evaluated statistically, without a per-entry accuracy cutoff against unavailable measurements.

## Calibrated observation law''')
s=s.replace('all reported measurements are independent','the calibrated measurements are independent').replace('* obs[i] is','* O[i] is').replace('* simplex[i] is','* Q[i] is')
s=s.replace('All posterior quantities condition on obs, simplex, restraint and readout together.', '''All cases require the following conservation checks with absolute tolerance 2e−6 per scalar. Write w[h] = sum_a mass[h,0,a]. The sum of w is one. Each row sum and each column sum of mass[h] equals w[h]. The bond matrix is symmetric with zero diagonal. Its total equals the sum of the free-free adjacency G = graph[:N,:N]. Its row sums equal mass.sum(axis=0) @ G.sum(axis=1).''')
s=s.replace('and within 2e−6 absolute error of its posterior probability.', 'on all cases. On calibrated reference checks only, each entry must also agree with its posterior probability to absolute error at most 2e−6.')
s=s.replace('is the joint probability','estimates the joint probability').replace('is the probability of graph','estimates the probability of graph')
s=s[:s.index('For each Z let')]+'''For each observable Z let μZ be its calibrated posterior mean, pZ its arithmetic mean over the eight returned histories, and dZ its dense estimate. For B use dB = bonds. For X, Y, R and F, dZ at row i is the sum of its row values for (h,a) weighted by mass[h,i,a] over h and a. Evaluate products on whole histories before averaging. All norms sum over every component with no alignment or centering.

For X, B, R and F use LZ(u) = ||u − μZ||². For Y define Dq as the Dirichlet law with concentrations 0.64 q + 0.36/13 (scalar broadcast) and use LY(u) = sum_i KL(Du[i] || DμY[i]) in natural logarithms. Evaluate the Dirichlet laws from the supplied rows without renormalization. For every axis let VZ = max(1e−8, E[LZ(Z)]) under the calibrated posterior.

The first-contact audit also measures uncertainty over trajectory and atom identity. Write M for the calibrated target mass. For F set U = 0.15 ||mass − M||² and W = 0.05 sum over h,i,a of M[h,i,a](1−M[h,i,a]). For every other axis U = W = 0. Each drifted case contributes the following root error per axis, with floor coefficient f from the table.

    sqrt( max(0, LZ(pZ) + 3 LZ(dZ) + U) / max(N f, VZ + W) )

Average these case errors equally within each population. The pooled score is the arithmetic mean of its four population means. The 20 reference checks contribute only hard checks. Each ceiling is inclusive with no rounding or extra tolerance.

| Error | f | Pooled | Early | Balanced | Late | Split |
|---|---:|---:|---:|---:|---:|---:|
LIMITS

Reward is 1 only if every hard check, all five pooled ceilings and all twenty population ceilings pass. Otherwise reward is 0.
'''
p.write_text(s)
