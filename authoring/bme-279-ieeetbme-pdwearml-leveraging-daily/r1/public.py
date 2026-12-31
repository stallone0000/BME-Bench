from pathlib import Path
p=Path("environment/CONTRACT.md")
s=p.read_text()
s=s[:s.index('* The target')]+'''* The target is intermittent, nearly linearly polarized tremor with a characteristic person-specific axis and frequency (4.65–5.95 Hz). Its major axis can deviate from that axis by up to 19 degrees, with a quadrature component along an orthogonal direction up to 16% of the major amplitude. Frequency can drift and shift under load by up to 0.82 Hz in total from the characteristic frequency. Each activity has its own phase, orientation drift and two or three bouts with smooth ramps and amplitude modulation. Major envelope peaks are about 0.3–1.25 m/s² before processing.
* Repetition rates are roughly 0.2–1.6 Hz. Movement and its harmonics vary within the record. A mechanical vibration sweeps through the tremor band (4.12–6.95 Hz) with amplitude modulated by the movement cycle, reaching about 0.6–1.22 m/s². Its second harmonic (normally 23–43% of its instantaneous amplitude) has an unknown phase offset and may fade out almost completely for fractions of a second at a time. These two components share a direction **at each instant**. Contact load changes that direction continuously, including two rapid reorientations per record. It can swing through large angles within a second and differs across tasks. It stays at least 42 degrees from the person's characteristic tremor line. Its slow and rapid changes need not track changes of tremor, tilt or voluntary motion.
* Nominal gravity is 9.81 m/s². The sensor sees changing gravity under tilt, motion harmonics, impulsive contact and brief damped oscillations in arbitrary directions. Impacts can exceed 2 m/s². There are also axis offsets, slow bias variation, independent broadband noise (about 0.05–0.10 m/s² standard deviation per axis) and rounding to 0.001 m/s² before processing. Any of these disturbances can overlap bouts or quiet stretches. There is no calibration trace, synchronized video, subject ID, regime label or diagnosis. Ordering and stress parameters are unavailable for inference.

'''+s[s.index('## Integration'):]
s=s.replace('Your return object is internal.', 'Return a non-None internal object.').replace('At each bin take the square root of the sum of the three densities times fs/M. P is the resulting vector.', 'At each bin and axis take the square root of that density times fs/M, i.e. sqrt(density × fs/M). P is the concatenation over axes and bins.')
s=s[:s.index('There are 16')]+'''Each of four acquisition regimes contributes 128 triplets, half at each rate. Regime membership is fixed before scoring. For each column take the arithmetic mean of its window values over all eligible windows of all activities and people in the indicated set. The two rates have equal weight per window. Count eligible windows directly, without averaging subject or regime rates. All three intensity subsets occur in every regime. Units are m/s².

| Quantity | Window value | Eligible windows |
| --- | --- | --- |
| E, vector error | mean over i of the Euclidean distance between X[i] and Y[i] | all |
| Q, quiet leakage | R(Y) | R(X) ≤ 0.04 |
| A, active amplitude error | absolute difference of R(X) and R(Y) | R(X) ≥ 0.18 |
| C, low-intensity and transition periodicity error | absolute difference of C(X) and C(Y) | 0.04 < R(X) < 0.18 |
| P, axis-resolved spectral error | Euclidean distance between P(X) and P(Y) | all |

All 25 upper limits apply independently. Comparisons are inclusive without rounding or tolerance. Reward is 1 only if every check passes, otherwise 0.

LIMIT_TABLE

## Execution requirements

Use deterministic CPU computation with installed libraries and two cores. Peak memory is limited to 512 MiB, measured as the verifier's peak RSS plus the largest child peak RSS (including the runner). Allow 600 seconds for the whole verifier. The smoke script and a separate full-length call tracing the integration path each have 30 seconds, as does each binary response after the input is written. A single Python process serves successive scored calls. Replaying a triplet after a different person or in a fresh process must reproduce every component within 1e-12 absolute difference.

The integration probe uses read-only channels and checks the call counts above. The supplied smoke script must still print (3, 450, 3) on its shortened 100 Hz example. Additional full-length checks include constant channels, tremor-free inputs, simple sinusoids and large spikes (up to 3.5 m/s² extra per component). These checks require valid, finite, in-range output and carry no recovery score.

Reserve stdin and stdout for the runner. Work offline. Do not use external data, grader internals, files outside the implementation for inference, network access, process inspection or persistent state derived from other calls. Cache fixed filter constants if useful.
'''
p.write_text(s)
p=Path('instruction.md')
p.write_text(p.read_text().replace('The current extractor', 'The contact direction shifts during regripping, and the vibration overtone can disappear. The current extractor').replace('intensity, periodicity and spectral shape','active intensity, transition periodicity and axis-specific spectral shape'))
