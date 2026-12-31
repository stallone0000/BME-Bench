from pathlib import Path
import sys
t=Path(sys.argv[1])
p=t/'environment/CONTRACT.md'
s=(t.parents[1]/'easy-pool'/(t.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('96 independent 24-packet recordings (24 each','64 independent 24-packet recordings (16 each').replace("No side channels", "No runtime writes in the workspace, side channels").replace("At time index t, sample j","On the target clock at time index t, sample j")
s=s.replace("The reference is", "The received columns can have a circular buffer offset as specified below. The reference is")
s=s.replace('For each received electrode i and sample j the data follow','''For each electrode i (canonical index) and sample j on the target clock, define the analogue trace X. Use the row associated with i wherever arrays have received rows.''').replace('eeg[i,j] = ((C[i] + field[u,i] + e[i]) @ bank)[j]\n               + g[i] @ aux[:,j] + w[i,j] + d[i,j]', '''X[i,j]   = ((C[i] + field[u,i] + e[i]) @ bank)[j] + g[i] @ aux[:,j]
    eeg[i,j] = a[i] X[i,(j − b[i]) mod 200] + w[i,j] + d[i,j]''')
s=s[:s.index('Every subsequent second')] + '''Every subsequent second, including during telemetry gaps, each electrode independently resets its entire vector to a fresh standard normal draw with probability h outside a disturbance interval and 1.6h inside. Otherwise it adds Gaussian drift with covariance s² I.

## Acquisition lanes

A packet has a common target clock. Missing readout headers hide both the starting slot b and the range multiplier a of several amplifier lanes. No sample crosses a packet boundary. All channels with i divisible by five have (b,a) = (0,1) throughout. Each other channel belongs to lane

    (floor(i / 5) + 2 (i mod 5)) mod 9

These nine lanes each have a single (b,a) shared by all their electrodes. Settings begin at (0,1) before the first packet. At packet zero every lane redraws. On each subsequent packet each lane independently redraws with probability r outside the disturbance interval and r + 0.29 inside, otherwise retaining both settings. A redraw selects b uniformly from the integers −3 through 3 and independently selects a uniformly from {0.72, 1, 1.39}. A redraw can repeat the current settings. Settings evolve even during full or partial loss. The aux monitors and all supplied calibrations are on the target clock, with sigma specified before range multiplication. Neither w nor d is multiplied by a.

Each recording has one hidden contiguous disturbance interval [start, stop), with integer start in [3,8] and stop in [15,21]. Base parameters are constant within a recording, with h in [0.02,0.12], s in [0.03,0.07], p in [0.05,0.12] and r in [0.12,0.38]. There is no specified prior over parameters or interval locations. Conditional on these and supplied calibrations and availability, all random draws are independent except for the dependencies specified above. Regimes emphasize drift, reseating, impulses and combined disruption. The regime and disturbance times are never provided. Transitions, carrier bank and interference can change on any packet. Channel losses include isolated drops, rotating zones and bursts. No training or calibration prefix is provided.

''' +s[s.index('## Output and physical checks'):]
s=s[:s.index('## Scoring')]+'''## Scoring

Use the following five losses for each recording. All means are uniform over the indicated pairs. All squared norms sum over the last axis. Let E = D − C and let B be the three true pair lengths of C. Half the squared coefficient norm gives mean waveform power for this bank.

* **W** is full-cap waveform RMSE in µV, the square root of the mean of ‖E‖² / 2 over all packet/electrode pairs.
* **A** is full-cap rhythm error in µV, the square root of the mean of ‖A − B‖² / 2 over the same pairs.
* **L** measures local contrast immediately upon a change of readout settings. Subtract from E its mean over the electrode's scale-2 group on that packet, coefficient by coefficient, including itself and all missing electrodes. Call this residual R. L in µV is the square root of the mean of ‖R‖² / 2 over received packet/electrode pairs whose actual (b,a) differs from the preceding packet, including changes from (0,1) at startup. Use realized C in the entire contrast calculation.
* **I** and **F** are Brier losses. Include each packet/node pair once for local nodes 4 through 141 whose group contains at least one received electrode on that packet. The usual token is the first maximizer of local_p[node−4, true current parent token, :]. An innovation has a true token different from that usual token. I averages the squared distance between the reported probability row and the true one-hot vector on innovations. F averages it on all other included pairs. Both use realized tokens.

For W and A use realized targets except on fully absent zones (no received electrode in that scale-1 group). On each such zone average the **squared losses** over its unobserved draws before taking recording means and square roots. Keep outputs fixed. Use the true current root when any lead is received. When M = 0, also average over the current root with weights global_p[true preceding root, :]. For each root, use zone_p[zone number, root, true immediately preceding zone token, :] and the three successive local_p rows along each electrode path. The weight of each of the 625 paths below that root is the product of these four probabilities. Decode the corresponding clean path and its pair lengths for each loss. Use zero for all pre-recording indices. This averaging includes the conditional variance. Hidden draws are never sent to the receiver.

Every scored recording has nonempty subsets for all losses. Each regime averages its recording losses equally, after any square roots. The pooled losses are equal-weight means of the four regime means. Reward is 1 only if every functional, integrity, resource and physical check passes and all 25 unrounded float64 losses are at or below their respective ceilings. Otherwise reward is 0.

| Ceiling | W | L | A | I | F |
|---|---:|---:|---:|---:|---:|
'''
p.write_text(s)
