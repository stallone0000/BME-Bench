from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('There is no speed score.', 'The assessment process has a 570 second guard within that budget. There is no speed score.').replace('All tensors are CPU torch.float64.', 'All input and output tensors are CPU torch.float64.').replace('There are K = P-W+1 archive windows.', '''There are K = P-W+1 archive windows. Packet p contains retained sample indices pL through (p+1)L−1. Window t of width d contains packets t through t+d−1 inclusive. Only complete windows are used, without padding or wraparound. You have the entire run, including future samples. No state carries between runs.''')
i=s.index('The observed correlation stack')
j=s.index('## Physical consistency')
s=s[:i]+'''The canonical measured correlation stack C is the output of `acquisition.scanner(R, mixing, nuisance + power[:,None,None] * motion)`. Power is an unknown fraction in [0,1] for each archive window. Both covariance terms are positive semidefinite. The reported blocks and windows describe clean components before leakage, nuisance or motion.

The archive uses locally oriented component maps. For each window t, each adjacent pair (2q,2q+1) shares one unknown polarity, independently drawn with equal probability from −1 and +1 across q and t. Let s[t,i] denote the polarity of component i. The archive encoder input at (t,i,j) is C[t,i,j] times s[t,i] times s[t,j]. This convention applies **after** the scanner, only at the encoder input. No polarity changes apply to the packet statistics, pilots, calibration or requested outputs. A simultaneous reversal of all signs in a window has no effect. You need not report polarities.

Call the frozen encoder on the entire oriented stack in chronological order, starting at index zero, to define the two noiseless archive arrays. All scan boundaries, weights, positional phases and patch conventions are those of the supplied source. There is no independent restart at a polarity change. Each retained scalar receives independent zero-mean Gaussian noise of standard deviation sigma. NaN marks an erasure. Opposite sides of a matrix are separate measurements.

For evaluation of missing entries the target is a **canonical re-encoding**. This is the noiseless output of the same encoder on C without the local sign changes, at exactly the scalar indices erased in the archive. The verifier uses the submitted archive matrices and power to construct the corresponding canonical prediction.

### Acquisition envelope

Pilot error SD is 0.24 percentage points. Activation error SD is 0.0204–0.0272. Independent base retention probabilities are 0.15–0.24 for fine scalars and 0.52 for coarse scalars. Some recordings also lose regularly spaced rows or suffer a two-frame reduction in retention. These probabilities describe sampling before those losses, with no fixed count. At least one scalar is missing overall.

Retained samples are separated by 1–3 nominal repetitions. The supplied kernel combines a slow Gaussian covariance (scale 5 repetitions, weight 0.24–0.46) with a complementary Gaussian-envelope oscillation (period 7–11, coherence scale 11–23 repetitions), plus a short Gaussian term (scale 1.4, weight 0.008) and white variance 0.0008. Gaussian scale is the standard deviation in the lag coordinate. Component amplitudes range from 0.6 to 1.4 before accounting for shared activity. Within-system loadings span 0.53–0.86. Some systems share a further source with changing relative sign.

Mixing interpolates between identity and a fixed permutation with leakage fraction at most 0.34. Background covariance includes an isotropic floor of 0.05 and two unit-scale Gaussian spatial profiles with total outer-product weight 0.12–0.31. Motion uses one of those profiles with weight 0.325–0.55 before multiplication by power. Power combines smooth variation with independent fluctuations. The supplied calibration tensors specify each run exactly.

'''+s[j:]
s=s.replace('predicted minus noiseless activations','predicted minus true canonical activations').replace('Prediction uses the submitted archive matrices and power in the same measurement definition','Both use the canonical convention above').replace('All six pooled limits','There is no rounding or ranking. All six pooled limits')
p.write_text(s)
p=Path('instruction.md')
s=p.read_text().replace('Spatial leakage and a moving subject also alter the measured connections.', 'Spatial leakage and a moving subject also alter the measured connections. The archive lost the local polarity conventions for pairs of component maps, so a link can appear to reverse sign between windows.').replace('unobserved activations','missing activations in a consistent orientation')
p.write_text(s)
