from pathlib import Path
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
old=root/'easy-pool'/(a.name+'__round-0')
new=root/'tasks'/a.name
s=(old/'environment/CONTRACT.md').read_text()
s=s.replace('# Sparse rotational subtraction angiography','# Dynamic rotational angiography with detector memory')
s=s.replace('Work offline on two CPU cores, within 3 GiB total and 600 seconds\nfor the entire verification including startup and scoring. There is no GPU.','''Use two CPU cores offline. There is no GPU.
The outer verifier has 600 seconds including startup, compilation and scoring.
Within that, elapsed wall time from verifier initialization through scoring
and the repeat must be at most 585 seconds. The larger of worker and child
peak RSS (Linux RUSAGE_SELF and RUSAGE_CHILDREN) must be at most 3072 MiB.
The environment has 4096 MiB for all processes together.''')
s=s.replace('## Arrays and clock','''The two required files must differ in bytes from their originals. Do not
add files under utils/ (Python bytecode caches ignored). The driver must
call project, prepare and fit once each in that order, including on the
blank probe in smoke.py. Geometry checks compare project, get_covariance
(scalar 1 and modifier [0,1,1]) and opacity_at with a supplied offset table
against the originals at matching shapes, absolute and relative tolerance
1e−12 each (absolute error ≤ 1e−12 + 1e−12 times absolute reference).
After the suite, the first graded scan is repeated. Maximum absolute change
across all returned elements must be ≤ 1e−9. A blank probe has no accuracy
threshold. It is still subject to all output and integrity checks.

## Arrays and clock''')
s=s.replace('15 to 20','17 to 20')
s=s[:s.index('Each exposure samples')] + '''Each underlying projection is instantaneous at the listed time, with
no time offset or wrap. The recorded frame also contains detector memory
as defined below. Junctions can have coincident primitives belonging to
distinct branches. Keep every row, including both sides of a tie. Width is
constant along a segment up to the supplied nominal scale. Centers and
rotations never move. The anatomical ordering does not guarantee flow direction.

The synthetic studies include transit delay, dispersion, focal attenuation
and recirculation. Pulses vary in shape, with asymmetric or log-normal
first passage, a weaker late return, and local variation in peak strength.
Some branches also fill from the distal end via a collateral. The two fronts
can overlap or produce separate peaks, with their relative contributions
changing along the branch. A pulse may extend beyond the scan. Neither
arrival times nor the presence or extent of collateral supply is annotated.
Graded base opacity is 0.018. Only the offset is scored as P.

''' + s[s.index('## Required result'):]
s=s[:s.index('## Grading')] + '''## Acquisition channel

Let I_f be the clean projection at camera[f] and time[f] **with** D[f]
applied. At each detector row and integer column u define

```
T_f(u) = 0.45 I_f(u−1) + 0.33 I_f(u−2) + 0.22 I_f(u−3)
S_f    = (1−a_f) I_f + a_f T_f
Y_−1   = 0
Y_f    = (1−b_f) S_f + b_f Y_(f−1)
image[f] = Y_f + background_f + streaks_f + noise_f
```

Use zero outside the detector for T. Trail travels toward increasing
columns. Retained signal stays at the same detector pixel across views,
including when the camera or shift changes. The two unknown fractions
a_f (readout trail) and b_f (persistence) are each in [0.02,0.46], scalar
per frame. Each can drift, fluctuate and switch abruptly between weak and
strong response one to three times in a study. Their transitions need not
coincide. No reset at transitions. These are synthetic response models.

Additive effects enter after persistence. Residual subtraction fields
include low-order trends and broad smooth lobes (spatial standard deviation
of the combined field 0.012–0.019 in intensity units). One to three signed
streaks per frame are single rows or columns or oblique Gaussian ridges
(0.45–0.90 pixel standard deviation), absolute amplitudes 0.065–0.155.
Independent zero-mean Gaussian read noise has framewise standard deviation
0.018–0.026. Intensities are signed and unclipped. Detector translation
includes drift, jitter and transient jumps. No nuisance parameters other
than D are returned. No acquisition channel effects enter the grading views.

''' + s[s.index('## Grading'):]
s=s[:s.index('Every regime contains')] + '''There are four regimes of 36 independent studies each, identified here
by F. The 20-view studies stress persistence, 19-view studies readout
changes and motion, 18-view studies rapid mixed-direction passage, and
17-view studies limited arc and crowding. All mechanisms may occur in
every regime. The regime score is the arithmetic mean of its study errors.
The pooled score is the arithmetic mean of the four regime scores.
Compute each column independently. Every one of the 30 scores must be
at or below its own limit. Reward is 1.0 for passing every check and 0.0
otherwise.

|Error|Definition per study|
|---|---|
|View|E on the entire stack of clean views|
|Thin|E on P for rows with nominal scale[i,1] strictly below 0.75 mm|
|Change|E on adjacent differences P[:,k+1]−P[:,k] over all rows and k=0…K−2|
|Width|Mean absolute error of R over all B segments|
|Motion|Mean over all F frames of the Euclidean distance between predicted and true D in pixels|
|Quiet|sqrt(mean((P predicted − P true)²)) on entries where P true is strictly below 0.065|

|Ceiling|View|Thin|Change|Width|Motion|Quiet|
|---|---:|---:|---:|---:|---:|---:|
''' + (a/'r1/table').read_text()
(new/'environment/CONTRACT.md').write_text(s)
p=old/'instruction.md'
s=p.read_text().replace('A single frame near peak enhancement can give a misleading picture of distal filling.', 'Residual signal from earlier views stays on the detector as the camera moves. Readout also trails across columns. Both effects change during the acquisition and can mimic slow filling or a second contrast front arriving from a distal collateral. Recover the underlying vessel enhancement before these detector effects.')
(new/'instruction.md').write_text(s)
