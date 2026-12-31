from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s.replace('Serial neck surface recovery','Causal neck surface recovery')
s=s[:s.index('once,')] + '''once from a clean directory containing the starter and your suffix. Only
installed Python packages are available to the extension. The worker calls
the function serially on read-only inputs. No external data, other submitted
files, subprocesses, file or network I/O, test inspection, modification of
measurement functions, or runtime patching. No mutable state between calls.
The returned radii must repeat exactly on identical input, even after
intervening courses. The verifier checks the starter bytes, the nonempty
suffix and upstream function integrity, and computes all scores separately.

Use CPU only. The container has two CPUs and 4 GiB memory. Peak worker RSS
must be at most 3072 MiB. Worker startup including imports has 30 s and each
scan response has 25 s including any first-call compilation. The suite has
840 s including generation, transport and measurement. The outer script
watchdog is 850 s and the verifier container timeout is 900 s.

''' +s[s.index('## Geometry'):]
s=s[:s.index('One call covers')] + '''Planning at fraction 0 is exact. A course consists of the initial portion
of (1, 3, 5, 8, 10, 12, 15) through fraction 5, 10 or 15. Each call
receives exactly **one** current acquisition. The worker commits the answer
before releasing another packet. It provides only your previously committed
surfaces in `history`, oldest first. No past raw data, future observations,
endpoint announcement, imputed days, feedback or revisions. An empty history
starts a course. H is the number of earlier acquisitions, 0 through 6.
The singleton scan dimension is retained throughout the call.

''' +s[s.index('## Input'):]
s=s.replace('| fx | T | Increasing treatment fraction numbers |','''| fx | 1 | Current fraction number |
| history | H,Z,A | Earlier returned planning radii converted to float64 |
| anchors | 24,3 | Planning xyz of bony landmarks in row correspondence with bone |''').replace('| T,24,2 |','| 1,24,2 |').replace('| T,Z,A,33 |','| 1,Z,A,33 |').replace('| T |','| 1 |')
s=s[:s.index('The scanner frame')] + '''The scanner uses the same angle grid and slice planes. After anatomical
change, each planning point (x,y) on slice i moves to
`(x cos φ − y sin φ + dx, x sin φ + y cos φ + dy)`. Bending and twist are
represented by independent affine functions of axial position for dx, dy
and φ. From the slab midpoint to either end the translation can change by
up to 1.85 mm in Euclidean norm and yaw by up to 0.026 rad. At the midpoint
each translation component is within ±1.85 mm and yaw within ±0.061 rad.
There is no through-plane displacement. These parameters can change between
scans. The bony landmarks follow this setup motion alone. Their measured
xy offsets have about 0.1 mm localization noise per component and a minority
of correlated mismatches with biases of several mm. The skin polygon is
transformed as a whole within each plane, then intersected by scanner rays.
''' +s[s.index('Sample k'):]
s=s.replace('The rings depend on absolute scanner radius and can contain several\nsuperposed oscillations with periods of a few to a dozen mm. Coherence\nextends across azimuths, with slowly varying amplitude across slices.\nAcquisitions can differ in phase, spectrum, blur, setup and missing\nfield of view.', '''Ring phase depends on the distance of the sample xy from an
unknown reconstruction axis. Its xy center varies affinely with z, typically
one to four mm off center at mid-slab with up to 1.65 mm additional shift
toward each end. The axis can jitter or jump between scans independently
of patient pose. Several oscillations with periods around 3–12 mm and
different amplitudes superpose, with combined RMS of order 200–300 HU.
Phase is coherent around the axis with smooth axial amplitude modulation.
Spectrum, phase, blur, setup and missing field of view vary by acquisition.''')
s=s.replace('shaped (T,Z,A)','shaped (1,Z,A)').replace('to recovered radii R and latent registered radii Y.', '''to the full sequences of committed radii R and latent registered radii Y.
Use t for acquisition index. For N values let Tail be the arithmetic mean
of the largest ceil(N/20) entries, counting ties with multiplicity up to
that count. Compute each Tail once across the entire course.''')
s=s.replace('Skin error is the mean of |D|. Detail error is the mean of','Skin error is\n  (mean(|D|) + Tail(|D|))/2. Detail error is the mean of')
s=s.replace('Target error is the mean of |C(R) − C(Y)| over scans and scored points.', '''Define missed protrusion M = max(0, min(C(R),0) − min(C(Y),0)).
  Target error is (mean(|C(R) − C(Y)|) + Tail(M))/2 over all scans
  and scored points including zeros.''')
s=s.replace('For each neck plane B is F times the unweighted least squares','For every acquired endpoint F from fraction 5 onward and\n  each neck plane, B is F times the unweighted least squares').replace('including\n  the planning pair','through F, including\n  the planning pair').replace('across neck planes.','across all such endpoints and neck planes.')
s=s[:s.index('Take the arithmetic')] + '''Each of six hidden regimes has 24 courses, eight at each final horizon.
Conditions include shell contact, eccentric rings, focal loss, large setup
motion, scatter and combinations. No regime label is supplied. For each
axis take the arithmetic mean of course errors in a regime and then the
arithmetic mean of the six regime values. The pooled mean and the largest
regime mean must both meet their respective limits.

LIMITS

Four additional courses check the interface and finite measurements only,
including minimum and maximum grids and zero and extreme motion. The first
is repeated after the other three to check exact determinism. These courses
are excluded from the error means. There are 741 scan calls in total.
Any exceeded limit or interface, execution, integrity or numerical failure
yields 0.0. Passing all conditions yields 1.0. These tolerances apply only
to this phantom study.
'''
p.write_text(s)
