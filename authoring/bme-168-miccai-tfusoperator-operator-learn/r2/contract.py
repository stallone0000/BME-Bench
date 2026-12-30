from pathlib import Path
a=Path.cwd().parent
root=a.parents[1]
p=root/'tasks'/a.name/'environment/CONTRACT.md'
s=(root/'easy-pool'/(a.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('# Online array calibration and pressure reconstruction', '''# Closed-loop ultrasound phantom reconstruction

The array delivers nine blocks of beams into a synthetic gel phantom. The controller applies a temperature-dependent electronic trim before each new pad transition. The controller observes the actual temperature map. The worker receives only the bench parameters, prescribed drives, commissioning data, hydrophone scans and optical phase readings. The physical sequence is fixed independently of worker predictions. Temperatures are relative to ambient and the model is for bench evaluation only.''')
s=s.replace('Keep every other supplied file unchanged.', 'Keep every other supplied file unchanged. All supplied files must remain regular files.')
s=s.replace('replacing epoch and drive and adding only the current scan','replacing epoch, drive and dwell and adding only the current acoustic and optical scan')
s=s.replace('No monitor traces are supplied at epoch 0.', 'No monitor or optical readings are supplied at epoch 0.')
s=s.replace('|shocks|8×8|rows are possible abrupt changes in fast load|','''|shocks|8×8|rows are possible abrupt changes in fast load|
|capacity|12×12×12|voxel heat capacity C in [0.8,1.2] in normalized energy units per K|
|absorption|12×12×12|absorbed energy coefficient α in [0.6,1.4] in the same energy units per MPa² per unit dwell|
|conductance|3×12×12×12|positive-direction face conductances integrated over one substep in [0,0.09] in energy units per K|
|retain|scalar|uniform temperature retention in (0,1)|
|windows|8×1728|nonnegative temperature sensor weights W with row sums one|
|gain|32×8|controller gain G, first 16 rows in µs with zero column means over those rows, last 16 in log transmission|
|dwell|3×Q|positive effective dwell factors for the current drive block, already including frequency weighting|''')
s=s.replace('|ms|3|positive trace noise standard deviations by band, MPa|','''|ms|3|positive trace noise standard deviations by band, MPa|
|bridge|8×16|optical path sensitivity matrix J in dimensionless load coordinates|
|pitch|scalar|positive path change per fringe in the same coordinates|
|osd|scalar|positive optical noise standard deviation in path units before wrapping|
|fringe|8|wrapped optical phases in radians in [−π,π)|''')
s=s.replace('Each volume p must have a positive peak and satisfy `abs(max(p)/max(T) − 1) ≤ 0.12` for its noiseless truth T.', 'Each volume p must have a positive peak.')
s=s.replace('Slips, baseline coefficients and pair positions may differ across bursts and bands.', 'Within these ranges, slips, baseline coefficients and pair start positions are independent uniform draws for each burst and band.')
s=s[:s.index('## Coupling and monitor scans')]+'''## Block timing and pad mechanics

The initial temperature rise Θ₀ is zero in all 12³ focal voxels. The fast load z₀ and slow deformation c₀ are zero eight-vectors. The first drive block uses X₀ from commissioning. At each epoch e ≥ 1 the servo first sets a trim R_e from the temperature rise at the start of the block. It holds this trim during the entire scan and drive block. With tanh applied elementwise,

```
R_e = G tanh((W vec(Θ_e)) / (0.55 K))
z_e = rho z_(e−1) + jump + noise
c_e = beta c_(e−1) + (1−beta) z_e
X_e = X₀ + R_e + H [z_e,c_e]
```

Here vec uses C order. Square brackets denote a concatenated column. The first 16 rows of H produce delay changes in µs with zero mean over sectors. Its last 16 produce log transmission changes. At each epoch jump is zero with probability 0.55. Otherwise it is a uniformly chosen row of shocks. Noise has eight independent zero-mean Gaussian entries with standard deviation sd. Draw independently at each epoch. If the proposed X_e exceeds the stated settled delay or log transmission bounds, redraw that epoch’s jump and noise together until within bounds. The servo trim stays fixed during redraws.

### Hydrophone

The monitor samples a partial transition. In commanded slot l, with t = fraction[l], the state is

```
z(l) = (1−t) z_(e−1) + t z_e
c(l) = (1−t²) c_(e−1) + t² c_e
Y_l = X₀ + R_e + H [z(l),c(l)]
```

In particular the first slot already includes the new trim. Bounds on settled states apply to the endpoints. There is no clipping during the transition. For each band the detector starts at g_−1 = 0 and follows

`g_l = lag g_(l−1) + (1−lag) p(b,mv[b],monitor[b,l],Y_l)`.

It runs once in commanded order without wrap. In recorded order j the noiseless electronics output is

`g_((j+h) mod N) + u + (2j/(N−1) − 1) r`.

Each band and epoch has an independent uniform integer slip h in [0,N−1], uniform u in [−0.024,0.024] MPa and uniform r in [−0.019,0.019] MPa. Add independent zero-mean Gaussian noise of standard deviation ms[b] to each reading and exactly two impulses at a uniformly chosen circularly adjacent recorded pair. Measurement noise does not feed back into g.

### Optical bridge

After settling, before the drives, the bridge samples all eight optical paths simultaneously. A shared unknown reference displacement o is drawn uniformly on [0,pitch) anew each epoch. The noise η consists of eight independent zero-mean Gaussian draws with standard deviation osd. Its units are path displacement. Optical errors are independent of the load and hydrophone errors. For the current J, pitch and osd,

```
u = J [z_e,c_e] + o 1 + η
fringe = 2π ((u / pitch + 0.5) mod 1 − 0.5)
```

Here 1 is the all-ones vector and mod 1 is the fractional part in [0,1). The bridge has no electronic trim contribution. J may change at every epoch.

## Thermal feedback and conservation

The settled drives at X_e have no detector effects. Only these drives deposit energy. Temperature remains fixed throughout the block until all 3Q exposures are complete. For any block of pressure volumes P and entering temperature rise Θ_e, define the following update. It applies at every epoch including commissioning and the last epoch.

1. Deposit energy at every voxel v. Set `U(v) = C(v) Θ_e(v) + α(v) sum_(b,q) dwell[b,q] P[b,q,v]²`.
2. Perform **three** diffusion substeps. At the beginning of each substep let θ = U / C voxelwise. For every interior face joining v to its positive neighbor w along axis d, add `conductance[d,v] (θ(w) − θ(v))` to U(v) and subtract the same quantity from U(w). Apply all faces simultaneously using that substep’s starting θ. There is no flux through exterior faces. The last positive face on each axis has zero conductance. Total U is conserved during diffusion.
3. Set `Θ_(e+1) = retain U / C` voxelwise, applying cooling once.

No other heat source or sink acts. The true recurrence uses noiseless fields and sets the next servo trim. The scored recurrence starts at the same zero map and uses only committed submitted fields. No temperature or trim array is returned by the worker or supplied by the verifier.

## Scoring

Write p and T for one submitted and true settled volume. All norms are Euclidean over all entries. Define the following six losses per session from the nine immutable commitments. Every mean is arithmetic.

* For true state X_e = [d_e,a_e], let L_e = sqrt((2π·0.4·‖D_e−d_e‖/4)² + (‖A_e−a_e‖/4)²). This measures unwrapped phase and log transmission at 400 kHz. Commission is L₀.
* Tracking is the mean of L_e over epochs 1 through 8.
* Peak is the mean over all nine epochs of the worst `abs(max(p)/max(T) − 1)` across the 3Q volumes of that epoch.
* Field is the mean of ‖p−T‖ / ‖T‖ over all epochs, bands and drives.
* Half-max is the mean over the same volumes of 1 − 2 |M(p) ∩ M(T)| / (|M(p)| + |M(T)|). M(p) contains every voxel with p ≥ 0.5 max(p), including ties and disconnected components.
* Thermal scores the deposited energy density and accumulated temperature equally. For each epoch let S(v) = α(v) sum_(b,q) dwell[b,q] P[b,q,v]² be the energy deposited in that block alone. For each of S and the post-cooling temperature rise Θ_(e+1), compute ‖submitted−true‖ / ‖true‖ over the entire grid. Average both errors over all nine epochs (18 terms). Past contributions cannot be changed.

Use unrounded float64 scores and inclusive limits. For Field and Half-max, average over the 3Q volumes within each epoch, then across epochs. All true volumes have positive peaks. Each regime contains 76 independent sessions. Its score is the mean of their losses. The pooled score is the mean of the four regime scores. Replay does not contribute to the means. The interleaved regimes cover tilted geometry, shadowed sectors with delayed pad motion, persistent mechanics with high detector lag and thermal retention, and split apertures with dropped elements. No regime identifier is supplied.

|Regime|Commission|Tracking|Peak|Field|Half-max|Thermal|
|---|---:|---:|---:|---:|---:|---:|
'''+Path('limits.md').read_text()+'''
Reward is 1 only if all 30 ceilings and every execution, integrity, interface, physical and replay check pass. Otherwise reward is 0. Evaluation may stop early on failure. After 64 completed sessions, if the sum of Tracking losses in each of the four regimes already exceeds 76 times its own ceiling, evaluation stops even if all remaining losses could be zero.
'''
p.write_text(s)
