from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s.replace('# Repeated-target EEG instrument','# Attended-image EEG instrument')
s=s.replace('Keep total memory below 3 GiB.', 'The verifier process, including its own overhead, must have peak resident memory at most 3072 MiB (maximum of Linux VmHWM and ru_maxrss). The container has two CPUs, 4096 MiB RAM and no GPU.')
s=s.replace('Temporary attention caches must be clear between calls.', '''No access to verifier state, other calls, hidden samples, seeds or labels is allowed. Use only the current input and the supplied calibration. Keep the instrument in evaluation mode with prog_si = −1 and all attention caches disabled and empty between calls. Repeating an identical inference or render call must agree in every output entry within 0.000001.

## Two release deadlines

There are six runs per group. The initial release takes place at the end of run 3 (zero-based). The verifier gives `infer` the first four recordings, saves its returned arrays by value and only then supplies all six recordings for the final release. There is no access to later measured samples at the initial deadline. Each call is self-contained and may also be tested in isolation. All schedules, templates and noise calibrations are known in advance. The two unobserved run slices of `eeg` and `gain` are filled with zeros at the initial deadline. They carry no measurements. The final call includes the same first four runs. An initial result cannot be revised.''')
s=s.replace('one dictionary per acquisition regime','one dictionary per call').replace('1–320','1–640')
s=s.replace('|eeg|','|seen|integer|Number of observed runs, 4 or 6|\n|eeg|').replace('Usable leads.', 'Usable leads, at least one per run.').replace('Positive dimensionless response gain','Positive dimensionless response gain on observed runs')
s=s.replace('|transition|R−1,J,J|Row-stochastic position transitions from run r to r+1|','''|transition|R−1,J,J|Marginal transition law of the attended position|
|pair_transition|R−1,30,30|Row-stochastic transition law of the ordered pair of positions|
|polarity|R,J|Display contrast sign, +1 or −1|
|attention|C,200|Calibrated attention potential in microvolts|
|depth|float|Dimensionless adaptation strength, 0 ≤ depth ≤ 1|
|decay|float|Fraction of adaptation retained between consecutive flashes, 0 ≤ decay < 1|''')
s=s.replace('The entire batch is available offline. ','')
s=s[:s.index('The hidden stimulus')] + '''The attended image and a recurring unattended image (the foil) have independent standard normal D-vectors e and f. Both remain fixed across the six runs. The desired image I is `calibration.screen` evaluated on float32 e, in its original contrast orientation. Pixel [0,0] is top left. Rows increase downward and columns to the right. The 8×8 pixels sample equal cells at their centers.

The state in run r is (Z[r],F[r]), the attended and foil slots. States are all ordered pairs (j,k) with j ≠ k in lexicographic order, starting (0,1), (0,2) and ending (5,4). Initial pair probability is initial[j]/5. The state evolves by pair_transition[r,old,new] from r to r+1. For every old (j,k) the sum over all new states with attended slot l equals transition[r,j,l]. Slot paths are independent of e and f. Initial and transition probabilities may be small or zero.

Write s = scatter and a = sqrt(1−s²). Each flash has a drive x[j]. At Z[r] it is a e + s ξ and at F[r] it is a f + s ξ, with a separate standard normal D-vector ξ at every occurrence. The other four drives are independent standard normal D-vectors. Each run starts with adaptation state b[0] = 0 in D dimensions. Within that run the following equations define the emitted potential at offsets u = 0,…,199 from flash j.

    v[j] = polarity[r,j] x[j]
    d[j] = v[j] − depth b[j]
    b[j+1] = decay b[j] + v[j]
    E[j,c,u] = sum_i d[j,i] h[i,c,u] + 1{j=Z[r]} attention[c,u]

Every flash affects the state, including distractors. The attention potential is independent of the contrast sign and does not enter the adaptation state. There is no residual state across runs. All E contributions add at their respective onsets, including overlaps. Lead gain multiplies their sum, including the attention term, before additive artifacts and noise.

''' + s[s.index('The recording also contains'):]
s=s.replace('The zero-lag power factor is one.', 'At zero lag rho⁰ = 1 even when rho = 0.')
s=s.replace('Return a pair of finite','Return a tuple or list of two finite')
s=s.replace('given the recordings.', 'given only the recordings observed by this deadline. The last two rows at the initial deadline are forecasts subject to the probability checks but excluded from the risks.')
s=s.replace('using all runs.', 'using all observed runs at this deadline.')
s=s.replace('The conditions are rows of M', 'For the quantitative risks the conditions are rows of the final M')
s=s.replace('The same instance serves all calls.', 'Support B from 1 through 96, including separate checks with zero and large signed inputs up to absolute value 12. A single instance serves the quantitative calls.')
s=s.replace('## Binary grading','''A second evaluation instance with `head.bias` increased by `torch.linspace(-15,15,self.V)` must meet the same render contract. On a common probe batch of eight standard normal conditions the maximum absolute change between the two returned tensors must exceed 0.1. Other interface checks include singleton batches, one live lead, zero temporal correlation, near-zero initial mass and scatter as small as 0.02 or as large as 0.92. There are no risk thresholds on these separate probes.

## Binary grading''')
s=s.replace('There are twelve regimes. Each has 320 independent groups.', 'There are six regimes of 640 independent groups each.')
s=s.replace('Let w[j]=P[0,j], A be the sum over j of w[j] M[j], and V[j]','For deadline t in {4,6} let w_t[j]=P_t[0,j] and A_t be the sum over j of w_t[j] M_t[j]. Event errors at t average over groups and runs 0 through t−1. Each deadline has equal weight. In the image metrics use w=w_6 and let V[j]')
s=s[:s.index('|Neural coordinates|')] + '''|Initial coordinates|Square root of mean (A_4−e)² over groups and coordinates|0.766|0.788|
|Final coordinates|Square root of mean (A_6−e)² over groups and coordinates|0.597|0.618|
|Root Brier|Square root of the average of the two deadline means of the sum over j of (P_t[r,j]−H[r,j])²|0.605|0.625|
|Event log loss|Average of the two deadline means of −ln(max(1e−12,P_t[r,Z[r]]))|0.574|0.595|
|Contrast|Square root of mean (Y−I)² over groups and pixels|0.361|0.372|
|Localized contrast|Square root of mean over groups and pixels of the sum over j of (w[j] V[j]−H[0,j] I)²|0.395|0.409|

The pooled value is the arithmetic mean of the six regime values **after** any square roots. Compare unrounded values. Equality passes for the error ceilings. Any nonfinite output, interface failure, missed limit or violated invariant gives zero. Otherwise reward is one. The public smoke checks shapes and finiteness on a single uncalibrated fixture.
'''
p.write_text(s)
