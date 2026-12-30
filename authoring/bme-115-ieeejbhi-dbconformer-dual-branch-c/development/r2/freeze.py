from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
p=t/'tests/phantom.py'
s=p.read_text().replace("axes = 'Field Erased Gain Aligned Weights Temporal Margin'.split()\nlimits = np.ones((13,7))","""axes = 'Field Erased Gain Weights'.split()
pooled = [.0405, .0585, .0086, .000017]
per_session = [.062, .094, .0107, .0000245]
limits = [pooled] + [per_session] * (len(names)-1)""")
p.write_text(s)
p=t/'tests/grade.py'
s=p.read_text().replace('mse(g-G),mse(z-Z0)/mse(Z0),','mse(g-G),').replace('**2,mse(pred[0]-truth[0]),(M-r)**2])','**2])')
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('Logit differences and tensor differences are formed in float32. Squaring, summation and averaging use float64.', 'Logit differences and electrode weight differences are formed in float32. The weight sum for fidelity, squaring and averaging use float64.').replace('| Temporal | E(t − T) |\n','')
s=s[:s.index('| Margin |')]+'''
Each of the twelve stress regimes has one independent six-window session. Its score on each axis is the square root of the arithmetic mean of its six contributions. The pooled score is the square root of the arithmetic mean of all 72 contributions. Apply each session ceiling separately to every regime, including the most severe combined disturbances. No regime label is provided to the monitor. Every bound is inclusive and evaluated before rounding.

| Scope | Field | Erased | Gain | Weights |
|---|---:|---:|---:|---:|
| Pooled | 0.0405 | 0.0585 | 0.0086 | 0.000017 |
| Each session | 0.062 | 0.094 | 0.0107 | 0.0000245 |

'''+s[s.index('Reward is'):]
p.write_text(s)
