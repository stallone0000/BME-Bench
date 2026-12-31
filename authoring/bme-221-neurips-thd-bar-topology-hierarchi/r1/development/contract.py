from pathlib import Path
import os
t=Path(os.environ["t"])
p=t/'environment/CONTRACT.md'
s=(t.parents[1]/'easy-pool'/(t.name+'__round-0')/'environment/CONTRACT.md').read_text()
s=s.replace('The suite has twelve independent regimes of five recordings each, with at most 32 packets per recording.', '''The scored suite has four regimes of twelve independent 24-packet recordings each, plus short interface checks. The memory gate measures the evaluation process peak RSS (≤ 3,145,728 KiB) and the time budget includes all checks.

Keep the class an instantiable torch.nn.Module. Output arrays must be writable snapshots, independent of caller mutations. For identical prefixes including interleaved instances, repeat runs and a fresh process, the maximum absolute difference per output may not exceed 1e-12. Reordering received rows together with their names, field and sigma must change P by at most 1e-7 and A by at most 1e-6. An input-response check adds the waveform of twice book row 2 to every received lead on one first packet. On that pair the maximum absolute change must exceed 1e-3 in P and 1e-2 µV in A. The probe checks and scoring require silent stdout. Interface probes can use partial, perturbed or noiseless signals, sigma from 0.3 to 25 µV, rotated kernels, near-Nyquist carriers, a single lead, all leads or none, even at startup. Only functional checks apply to these probes.''')
i=s.index('* For each received')
j=s.index('## Output')
s=s[:i]+'''* `aux` (3,200) gives synchronized band-filtered interference monitors in µV, including during complete lead loss. Each trace can overlap the neural rhythms and carries a varying broadband component. Monitor waveforms are measured covariates, independent of the clean tokens and pickup given the bank. Their distribution is unspecified. Expect monitor coefficient lengths around 12–24 µV and periods with very little energy outside the bank.

## Contact and interference model

For each received electrode i and sample j the data follow

    eeg[i,j] = ((C[i] + field[u,i] + e[i]) @ bank)[j]
               + g[i] @ aux[:,j] + w[i,j] + d[i,j]

Here i indexes the same physical electrode across terms, u is the single current pickup state, and the clean target excludes all interference. Errors e are independent zero-mean Gaussian coefficient errors with the supplied standard deviations sigma. Background w is independent white Gaussian sample noise with standard deviation 1.5 µV. Each sample independently has probability p of a contact impulse d drawn from a zero-mean Gaussian with standard deviation 95 µV, otherwise d is zero.

Each physical electrode has its own unobserved dimensionless three-vector g of coupling gains. At startup these are independent standard normal vectors. Every subsequent second, including during telemetry gaps, each electrode independently resets its entire vector to a fresh standard normal draw with probability h. Otherwise it adds Gaussian drift with covariance s² I. All latent draws and measurement noises are independent except for the stated dependencies. Regime parameters are fixed within a recording, unknown to the receiver and never supplied as labels. Across workloads h ranges from 0.02 to 0.12, s from 0.03 to 0.07 and p from 0.05 to 0.12. The regimes stress drift, reseating, impulsive contamination and combined disruption. Transitions, carrier bank and interference can change on any packet. Channel losses include isolated drops, rotating zones and bursts. No training or calibration prefix is provided.

''' +s[j:]
s=s.replace('except for token loss (all packet/node pairs)','except for the two local token losses (specified subsets of packet/node pairs)')
s=s[:s.index('| Loss (lower')] + '''For every local node v from 4 to 141, define its usual index as the first maximizer of `local_p[v-4, true_current_parent_index, :]`. A node is an innovation when its true current index differs from that usual index, and is conforming otherwise. Score the two subsets separately, including unmeasured branches. Each recording has both. In each subset, average the sum of squared differences between the supplied five probabilities and the true one-hot vector uniformly over its packet/node pairs.

| Axis | Loss per recording |
|---|---|
| W | Waveform power error ⟨sum(E²)⟩ / 2 in µV² |
| L | Local contrast error ⟨sum(R²)⟩ / 2 in µV² |
| A | Rhythm amplitude error ⟨sum((A − B)²)⟩ / 2 in µV² |
| I | Innovation Brier |
| F | Conforming Brier |
| O | Zone outage Brier ⟨1 + p·p − 2q·p⟩ |

Each regime averages its recording losses equally. Pooled losses average the four regime means equally. Reward is 1 only if all interface and physical checks pass and all 30 unrounded float64 losses are at or below their respective ceilings. Otherwise reward is 0.

| Ceiling | W | L | A | I | F | O |
|---|---:|---:|---:|---:|---:|---:|
'''
p.write_text(s)
