from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('All array arguments except visibility are NumPy float64 and may be non-writeable.', 'These positional arrays use NumPy float64 except for the Boolean mask. All may be non-writeable.')
s=s.replace('## Signal and instrumentation','''Before each recover call the runner sets the read-only tuple `self.front_end = (neg, fraction, rate, L, P, sd)`. Do not replace it. Array entries are in retained acquisition order and may be non-writeable. Only current settings are delivered. The tuple is absent during calibration.

| Item | Type and shape | Meaning |
| --- | --- | --- |
| neg | NumPy int64 (C,) | Negative input for each lane, **zero-based row** in the retained montage, distinct from its positive input c |
| fraction | NumPy float64 (C,) | Negative input weight, zero or in [0.6,1] |
| rate | NumPy float64 (C,) | DC feedback coefficient in [0.11,0.44] |
| L | NumPy float64 (C,3) | Fixed dimensionless cable pickup map in electronics lane order |
| P | NumPy float64 (C,3) | Fixed dimensionless rebound map in physical electrode order |
| sd | Python float | Current standard deviation of each of three mechanical drives, in µV, in [3,7] or [9,16] |

The crossbar configuration (neg, fraction, rate) can change abruptly at any frame boundary. It is a permutation of negative contacts with individually weighted returns. A zero weight leaves a single-ended channel. A negative contact can contribute even when its own packet is lost. Channel c always transmits on lane c. A switch leaves every stored state in its original order. The maps can overlap neural topographies, especially P. They are supplied in full. The mechanical drives themselves are hidden.

## Signal and instrumentation''')
i=s.index('   The analog input')
k=s.index('6. Up to one fifth',i)
s=s[:i]+'''
### Mechanical pickup and DC feedback

Write `j` for the current frame. The two hidden three-vectors `m[j]` and `h[j]` are in equivalent input µV. At each frame a fresh independent mechanical drive has components `m[k,j] ~ Normal(0, sd²)`. The delayed contact response obeys
`h[0] = 0` and `h[j+1] = 0.48 h[j] + m[j] + xi[j]`, with independent Gaussian components of xi of mean zero and SD 0.55. The same drive produces a direct electrical transient in that frame.

The rebound waveform is `q[n] = sin(π n / 17)²` for n = 0,…,17 and zero for n = 18,19. For each nonnegative sample t = 20j+n, the buffered potential is
`Y[:,t] = X[:,t] + (P @ h[j]) q[n]`.
Set Y and r to zero for t = −2,−1. For any buffer time s used in frame j, define

```
W_j[c,s] = Y[c,s] - fraction[c] * Y[neg[c],s] + r[s]
U_j[c,s] = W_j[c,s] + p[s]
```

Use the **current** crossbar even when reading the previous frame's last two samples. The common reference and pilot enter once, downstream of differencing.

Each lane has hidden gain g, delay d and DC offset b, all constant within a frame. Suppress the c,j indices on these scalars. Let `l = min(1,floor(d))` and `f = d-l`. For t = 20j+n, the fault-free voltage is

```
V[c,t] = g * ((1-f)*U_j[c,t-l] + f*U_j[c,t-l-1]
              + b + (L @ m[j])[c] * exp(-n/8))
```

Thus gain applies to every term. Neither b nor the direct transient passes through the sample delay or negative input. The DC loop samples the undelayed bus before pilot injection, using all 20 samples. Its stored offset at startup has independent zero-mean Gaussian entries with SD 32. At frame end,

```
b[c,j+1] = (1-rate[c])*b[c,j] - rate[c]*mean_n(W_j[c,20j+n]) + eta[c,j]
```

Here eta is zero-mean Gaussian with session SD in [0.64,0.95]. This update uses the ending frame's settings. All states evolve on all lanes, even through packet loss, contact faults and changes of reference. The target always excludes mechanical pickup, reference, feedback offsets and pilot.

### Clocks and transmission

Initial gains and delays are independent uniform draws on [0.72,1.28] and [0.05,1.95]. For each subsequent frame add independent zero-mean Gaussian steps of SD 0.005 and 0.009 respectively, clipping to [0.65,1.35] and [0,2]. At several unannounced frame boundaries a resynchronization replaces both values for about a third of the montage with new initial draws. The stored DC offset and mechanical state persist through resynchronization.

'''+s[k:].replace('6. Up to one fifth','Up to one fifth')
s=s.replace('A replay can include received samples set to zero.', 'Replay may include received samples set to zero, and an arbitrary change to later voltages and crossbar or drive metadata must leave the common prefix unchanged within the same tolerance.')
s=s.replace('**Shared** measures slow voltage error. Define B(Y)[c,h] as the arithmetic mean of Y[c,200h:200h+200] for h = 0,…,9. The loss is the mean of B(Ŝ − S)². Square after averaging.', '''**Slow** measures both branches over nonoverlapping 400 ms intervals. Define B(Y)[c,k] as the arithmetic mean of Y[c,80k:80k+80] for k = 0,…,24. The loss is `(mean(B(Ŝ − S)²) + mean(B(D̂ − D)²))/2`. Square after averaging each branch separately.''')
s=s.replace('**Selected** is the mean of B(D̂ − D)² using the same nonoverlapping one-second intervals.', '''**Rebound** measures spurious or missing protocol activity with the temporal shape of the mechanical response. Let `u = q - mean(q)` across the 20 samples. For every lead and frame compute `sum_n(u[n]*(D̂ − D)[c,20j+n]) / sum_n(u[n]²)`. The loss is the mean square of these C×100 amplitudes, including startup and quiet periods. Use the original source clock.''')
s=s.replace('28 sessions per regime','20 sessions per regime').replace('the 28 sessions','the 20 sessions').replace('336 sessions','240 sessions').replace('| Shared |','| Slow |').replace('| Selected |','| Rebound |')
s=s.replace('After that roughly half','After that at least eight and roughly half').replace('0.8–2.15','0.8–1.85')
p.write_text(s)
