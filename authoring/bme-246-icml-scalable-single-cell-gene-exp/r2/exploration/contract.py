from pathlib import Path
import sys
t=Path(sys.argv[1])
s=(Path('easy-pool')/(t.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('Two-lane expression reconstruction','Single-cell reconstruction from buffered readouts')
s=s.replace('executing both forward methods','calling the supplied modules through their PyTorch call interfaces (including decoder cross-attention) and executing both forward methods').replace('inputs or model parameters','inputs, evaluation mode, model parameters or buffers')
s=s.replace('B is even','B and L are even').replace('equal within a lane pair','equal within a four-cell packet')
s=s.replace('Nonnegative independent index-read tallies by cartridge, cycle, readout and indicated orientation (0 direct, 1 reversed).','Index tallies by cartridge, tag channel position, readout and binary bin. See below.')
s=s.replace('## Measurement','''## Capture

Two consecutive cycles share one packet. For cartridge c and packet h = 0,…,L/2−1 the four slots have addresses a = 2t + d, where t and d are bits for cycle within packet and lane. Define i(a) = pairs[c,2h+t,d]. All addresses, masks and tag bins below are zero based.''')
s=s.replace('Before the readout is registered,','''There are two alternating capture buffers. Let u[c,h] be the unobserved buffer bit. It starts equiprobably on each cartridge and can switch at packet boundaries with an unknown probability in (0,0.5). A buffer can persist throughout a cartridge. Its log capture contrast g[j] is unknown, shared across cartridges, and centered over the full panel. The two buffers have reciprocal gene multipliers. Buffer identity also determines the index convention.

Before the readout is registered,''').replace('m[z[c],j] composition','m[z[c],j] exp((1 − 2u[c,h]) g[j]) composition')
s=s[:s.index('Each readout has')] + '''## Routing and index reads

Each packet has two hidden address masks s[c,h,b] in {0,1,2,3}, one per readout b. The low bit swaps lanes. The high bit swaps cycles. For every measured gene j in band b,

```text
counts[i(a),j] = X[i(a XOR s[c,h,b]),j]
```

The same mask applies to all four addresses for that readout. This is a permutation, conserving each gene's packet total exactly. Physical tracks, depth and target coordinates stay fixed. No routing crosses a packet boundary. The four mask bits start independently fair on each cartridge. They can flip separately between packets, with unknown time-varying probabilities below 0.5, including bursts. There is no continuity across cartridges.

Each cartridge has a fixed unknown wiring bit w[c], independently fair. The index convention is reversed when v[c,h] = u[c,h] XOR w[c] equals 1. The two tag positions for each packet report different bits of the mask. For k = 0 (lane) or 1 (cycle), and bin y in {0,1},

```text
bit = floor(s[c,h,b] / 2^k) mod 2
E(tags[c,2h+k,b,y]) = λ × (0.84 if y == (bit XOR v[c,h]) else 0.16)
```

The index coverage λ is positive, unknown and shared within a field. Conditional on hidden quantities, tag counts are independent Poisson draws, independent of X and the spikes. Both bins can be zero. The buffer process, wiring, mask trajectories, lot labels and biological tracks are generated independently before selection for nonempty scoring populations. Neither the sign of g nor any engineering label is an output target.

''' + s[s.index('## Output'):]
s=s.replace('On a calibration probe that exchanges the first two three-row lineage blocks of latent,','On a calibration probe using each of the three-row lineage block orders [1,0,2,3,4] and [2,4,0,3,1] in latent,').replace('on that probe.', 'for each permutation. Direct calls and panel.run must agree to 1e−6 per tensor on the same inputs.')
s=s.replace('Six private regimes each contain 72 fields','Four private regimes each contain 192 fields (768 to 960 cells per scored field)').replace('Split is mean J over cells whose two readouts have different true orientations.', 'Discordant is mean J over all cells in packets where v[c,h] = 1 **and** s[c,h,0] ≠ s[c,h,1].')
s=s.replace('the six regimes','the four regimes').replace('3072 MiB','2048 MiB')
s=s[:s.index('| Regime')] + '''| Regime | Lineage | Active | Resting | Ambient | Discordant | Boundary |
|---|---:|---:|---:|---:|---:|---:|
TABLE

''' + s[s.index('Reward is'):]
(t/'environment/CONTRACT.md').write_text(s)
