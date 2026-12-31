from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
def sub(start,end,val):
 global s
 i=s.index(start);j=s.index(end,i)
 s=s[:i]+val+s[j:]
sub('Return NumPy arrays.', '## Data at', '''Return NumPy arrays. The pipeline uses float64 for scoring. Inputs are read-only. Use only the measurements and graph for this case. Make each answer deterministic and independent of invocation order. Do not change the driver, patch fixed functions or constants, access test files or inspect other processes. No external services or downloads. Python 3, NumPy, SciPy, NetworkX and CPU PyTorch are available.

The budget is 2 CPUs, 3 GiB peak worker RSS (3,145,728 KiB), 540 s wall time for the Python worker including imports, generation and scoring, and 600 s for the entire verification. The public smoke case is a miniature wiring example outside the scored tree-size range.

''')
s=s.replace('| blood |','| ray | E × 2 × W | signed scanner coordinate in mm normal to a family of reconstruction bands, at each stored station |\n| blood |')
s=s.replace('The full delayed acquisition samples its own blurred signal','The delayed acquisition samples its own anatomical signal after axial blur').replace('both `radius` and `hu`','`radius`, `hu` and `ray`')
sub('The benchmark uses','## Scoring','''These engineering phantoms model two overlapping coordinate systems. Anatomy moves between acquisitions. A reconstruction artifact is shared across the tree in scanner space and can resemble a persistent filling defect. A different contrast disturbance can affect one vessel in either or both passes. Realizations, nuisance parameters, group membership and sampling frequencies are withheld.

* Each vessel is clear or contains one or two compact casts. Each has roughly linear, possibly unequal shoulders, sometimes a flat core and a peak from 0.14 through 1. Its positive support spans 2–16 stations within the target. In pairs there is at least one patent station between deposits. Burden can cluster within motion blocks. Guard stations contain no clot. There is no inter-vessel blur.
* Reference geometry is tapered with small correlated fluctuations. The delayed wall estimate has a multiplicative calibration change up to 5%, smooth relative distortion of roughly 4% and independent relative noise of roughly 4–7%. Smooth distortion moves with the vessel. Independent readout noise follows sampling even at clamped ends. Radii are positive.
* At anatomical station k the pre-blur mean in HU is `45 + B(k) × (1 − M(k)) × (1 − F(k))`. F is true occupancy, shared by both passes. In each pass, unobstructed enhancement B is the supplied blood estimate times a positive local factor. That factor includes a block and edge offset (combined within ±9%) and smooth, approximately linear or quadratic longitudinal drift of several percent. The blood estimate includes the local transit vector plus the positive part of the cardiac pool vector plus summed transit vectors, with the positive part taken over the combined global term. M is transient dilution between 0 and 0.8, zero or a compact interval per pass, potentially crossing a crop boundary or overlapping clot. Its shape and location may differ across passes.
* Each pass blurs its own full 40-station anatomical signal. The axial kernel at integer lag t is proportional to `exp(−t²/(2 × psf²))` for `abs(t) ≤ floor(4 × psf + 0.5)`, zero elsewhere, normalized to unit sum. Use nearest-end continuation. PSF standard deviations span 0.68–1.80 stations. Apply the respiratory displacement to this blurred signal as specified above.
* Stored HU include an **additive** term `g × A(ray)` after resampling. A is a smooth scanner profile in HU common to all edges of that pass. It contains two dark, approximately Gaussian bands with widths around 1–2 mm in standard deviation, depths of tens to about 165 HU each, and weaker bright side lobes. The two acquisitions have related band locations with millimeter-scale shifts and changing amplitudes. Gain g is constant per vessel and pass, in [0.75, 1.25]. Ray coordinates vary approximately linearly along each row in either direction. They describe scanner sampling, with no correspondence constraint between passes. There is no extra shift or blur on this additive term.
* Independent Gaussian noise (standard deviation given by noise, about 11–17 HU), occasional signed streaks of 4–8 noise standard deviations and sporadic NaNs affect the stored measurements. HU are unbounded. One pass of a vessel may have very little usable data. No HU coverage minimum applies to the aligned crop.

Hidden conditions vary the balance of paired shadows, low bolus and mixing, fragmentation with asymmetric resolution, and motion uncertainty with dropout. There is no prescribed reconstruction model, tie-breaking convention for ambiguous estimates or separate prediction of nuisance fields.

''')
s=s.replace('Absolute ΔV in mL','(absolute ΔV + sum over edges of absolute ΔV_edge)/2 in mL, where V_edge is the contribution of that edge to V').replace('(absolute ΔQ + (absolute ΔC + absolute ΔP + absolute ΔG)/3)/2','(absolute ΔQ + (absolute ΔC + absolute ΔP + absolute ΔG)/3)/4 + (mean over edges of absolute change in edge grade)/2')
sub('Each of 12','### Acceptance','''Each of four regimes has 896 trees. Average cases equally within each regime, then average regime means equally for the pooled row. All six pooled ceilings and all six ceilings in **each** regime must hold. Comparisons use unrounded values with equality passing.

Additional mandatory checks include the following.

* Both extension suffixes must be nonempty and syntactically valid, and each must differ from its starter after Python AST normalization. Fixed driver and module prefixes including the marker must remain byte-identical. Fixed functions, bindings and grade thresholds must remain intact at import and after evaluation. Supplied indices must agree with the path and grade definitions above within absolute error 1e−12.
* Repeated calls in reverse order must reproduce offsets exactly and fields within absolute error 1e−12. Permuting vessel rows and remapping parent indices must permute outputs correspondingly. Offsets must match exactly and fields within `1e−5 + 1e−5 × abs(original)` elementwise. Inputs must remain unchanged.
* Validity checks include minimum and maximum tree, spacing and PSF sizes, all-patent trees, complete occlusions and severe one-vessel dropout. Across scored cases at least one offset must be nonzero and at least one occupancy positive. Every output must satisfy the type, range, shape, block rigidity and volume constraints.

Reward is 1.0 only if every check and ceiling passes within budget. Any failure, including a runtime error, gives 0.0.

''')
s=s[:s.index('| 1 |')]
p.write_text(s.replace('The blood estimate includes the local transit vector plus the positive part of the cardiac pool vector plus summed transit vectors, with the positive part taken over the combined global term.', 'The fixed fusion computes blood for row i as `transit[i] + max(0, pool + sum over all transit rows)` componentwise.'))
