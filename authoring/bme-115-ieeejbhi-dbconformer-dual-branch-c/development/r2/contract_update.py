from pathlib import Path
p=Path("../../tasks")/Path.cwd().name/"environment/CONTRACT.md"
s=p.read_text()
s=s.replace('Samples n =','Windows abut without overlap or padding. The session clock at window j is 4j + t seconds, starting at j = 0. Samples n =')
s=s.replace('### Bridging and sampling','''### Workload envelope

The clean RMS over all electrodes and samples in a window lies in [3.85, 4.15] microvolts. Each window has twelve lower-noise contacts with sigma between 0.9% and 1.3% of clean RMS and eight higher-noise contacts between 12% and 16%. Contact membership can change. The spectral condition number (largest divided by smallest singular value) of the bridge inverse applied to the eight spatial modes lies between 1.5 and 3.5. This refers to the map from mode coefficients to U before delay and excludes the additive drive.

Between 19% and 33% of entries are unavailable per window. Eight disjoint outages each remove six to eight consecutive samples on every electrode. Additional contact groups can lose 120 consecutive samples and losses can overlap. The longest simultaneous loss within a window is six to eight samples. ADC clipping uses the noisy voltage before unmarked faults. A clipped sample and any other unavailable sample are represented identically. Neither the mask nor a window edge implies periodic extension of the analog state. The DFT support test alone uses the finite window with no padding.

### Bridging and sampling''')
s=s.replace('The first window and one further window','The first window and one further window (j = 2, 3 or 4)').replace('All tones start at zero phase.', 'All tones start at zero phase. No tone is applied outside J, including at n = 128 and 640.')
s=s.replace('Weights must be nonnegative','The same 2e-5 absolute tolerance applies to each of the six traced module inputs and outputs (for the classifier, its logits). Weights must be nonnegative')
s=s.replace('E denotes','Logit differences and tensor differences are formed in float32. Squaring, summation and averaging use float64. E denotes')
p.write_text(s)
