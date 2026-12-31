from pathlib import Path
a=Path(__file__).resolve().parents[1]
repo=a.parents[1]
p=repo/'tasks'/a.name/'environment/CONTRACT.md'
s=(repo/'easy-pool'/(a.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('with detector memory','with an interleaved detector')
s=s.replace('Use two CPU cores offline.', '''Use at most two CPU cores offline. The container sets OpenBLAS, OpenMP,
MKL and Torch thread counts to two and the OpenMP wait policy to passive.''')
s=s.replace('the\nblank probe in smoke.py.', '''the
blank probe in smoke.py. Pass the exact state object from prepare to fit.
The isolated worker must import and run successfully. The scan keys, shapes,
dtypes and array contents must remain unchanged.''')
s=s.replace('against the originals at matching shapes,','''against the originals at matching shapes using finite NumPy arrays.
The parity probe uses the first four grading cameras, offsets sampled in
[0,0.5] and times 0, 0.13, 0.5, 0.87 and 1. Compare with''')
s=s.replace('one calibrated camera','one nominal camera')
s=s.replace('Centers and\nrotations never move.', 'World centers and local frames are fixed.')
s=s.replace('acquired center minus calibrated center in pixels, column then row','translation of the optical center in pixels, column then row')
s=s.replace('D translates all\nprojected centers of that frame equally after projection, with no change\nto covariance.', 'D translates each frame after the geometric correction below.')
s=s.replace('The full covariance for primitive i is axial plus radial times\nR[branch[i]]². For displacement h from the shifted center, squared distance','''For primitive i let C0 be axial plus radial times R[branch[i]]².

## Unobserved acquisition geometry

During acquisition, each exposure has a residual similarity transform about
the principal point o = ((H−1)/2,(H−1)/2). It represents changes in roll and
magnification. With I₂ the identity and Mᵀ the transpose, use

```
M_f = [[1+g_f, −h_f], [h_f, 1+g_f]]
center = o + M_f (uv − o) + D[f]
covariance = M_f (C0 − 0.3 I₂) M_fᵀ + 0.3 I₂
```

The dimensionless coefficients satisfy |g_f| ≤ 0.075 and |h_f| ≤ 0.12.
Both vary with low-frequency flex, jitter and one to three shared slip
events with separately signed changes. They can saturate at the bounds.
D has its own drift, jitter and transient or sustained jumps. Neither the
first frame nor the average transform is constrained to be the identity.
The detector variance stays fixed in pixel units. The transform preserves
orientation and does not rescale opacity. Clean grading views use M = I₂
and D = 0. The public project function always returns nominal geometry.

For displacement h from the resulting center, squared distance''')
s=s[:s.index('Let I_f be')] + '''Let I_f be the projection after geometric correction, including D[f].
Even rows (zero-based) belong to bank r=0 and odd rows to r=1. Write
d=+1 for bank 0 and d=−1 for bank 1. Within a row, at column u, use

```
T_f(u) = 0.45 I_f(u−d) + 0.33 I_f(u−2d) + 0.22 I_f(u−3d)
S_f    = (1−a[f,r]) I_f + a[f,r] T_f
Y_−1   = 0
Y_f    = (1−b[f,r]) S_f + b[f,r] Y_(f−1)
image[f] = Y_f + background_f + streaks_f + noise_f
```

Use zero outside the row for T. Retained signal stays at the same detector
pixel as the camera and geometric correction change. The readout trail
fractions a and persistence fractions b are in [0.02,0.46]. Each of the
four sequences has its own weak and strong response periods, with one
to three abrupt switches, drift and fluctuations. Switches can occur at
different times. Memory continues through each switch. No bank exchanges
charge with the other. These are synthetic response models.

''' +s[s.index('Additive effects'):]
s=s.replace('Detector translation\nincludes drift, jitter and transient jumps. No nuisance parameters other\nthan D are returned.', 'Return only P, R and D. Flex coefficients, detector responses and\nflow regimes are unobserved.')
s=s.replace('36 independent studies','48 independent studies').replace('changes and motion','changes, flex and translation')
s=s.replace('Both files must change.', 'Both files must change.').replace('prepare are unshifted','prepare are nominal, unshifted')
s=s[:s.index('|Pooled|')]+(a/'r2/table').read_text()
s=s.replace("otherwise.\n\n|Error|","""otherwise.

All errors are nonnegative. If, for the same metric in every regime, the
accumulated error sum already exceeds 48 times that regime's ceiling,
the verifier may end grading early with reward 0.0. Even perfect remaining
cases could not recover a pass. In this case reported scores are optimistic
lower bounds with zeros for the unprocessed cases. The repeat and integrity
checks still run on the processed portion. A pass requires all 192 studies.

|Error|""")
p.write_text(s)
# Wrap paragraphs without touching code or tables.
import textwrap
s=p.read_text()
p.write_text('\n\n'.join(group if group.startswith(('#','|',chr(96))) else textwrap.fill(' '.join(group.splitlines()),width=79,break_long_words=False,break_on_hyphens=False) for group in s.strip().split('\n\n'))+'\n')
