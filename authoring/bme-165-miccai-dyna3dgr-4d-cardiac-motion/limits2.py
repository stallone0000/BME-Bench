from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
p=t/'tests/phantom_suite.py'
s=p.read_text()
table=Path(sys.argv[1]).read_text().strip().splitlines()
axes=['tracking','intrinsic_shape','volume_ratio','reconstruction','velocity']
data=[row.split() for row in table]
assert len(data)==5 and all(len(r)==5 for r in data)
vals=[dict(zip(axes,map(float,col))) for col in zip(*data)]
p.write_text(s[:s.index('POOLED_CEILINGS =')]+'POOLED_CEILINGS = '+json.dumps(vals[0],indent=4)+'\n\nREGIME_CEILINGS = '+json.dumps(vals[1:],indent=4)+'\n\n\n'+s[s.index('def compile_ref_kernel'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
rows=['|'.join(line.split('|')[:3])+'| '+' | '.join(r)+' |' for line,r in zip([l for l in s.splitlines() if l.startswith(('| Tracking','| Intrinsic shape','| Volume ratio','| Reconstruction','| Velocity'))],data)]
p.write_text(s[:s.index('| Axis |')]+'''| Axis | Sequence statistic | Pooled | Exchange | Interleaving | Leakage | Dropout |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(rows)+'''

There are four acquisition regimes of six sequences each. Their respective stresses are strong exchange and wide slice profiles, severe line-dependent temporal mixing, large paired-slice leakage with ghosts and impulses, and missing planes with delayed regional contraction. Every regime includes the full signal model. No regime label is provided to the fit.

On each axis the pooled statistic is the unweighted arithmetic mean of the 24 sequence statistics. Each regime separately has a ceiling on the root mean square of its six Q-weighted sequence statistics. For a sequence define

```
Q² = mean over t,z,row,column of
     valid[t,z,row,column] × sum over k,i of
     0.5 (mix[z,t,k]² + alternate[z,t,k]²) profile[k,z,i]²
```

Use all slots including invalid samples in the denominator. Q is the nonnegative square root. This measures the row energy of the known masked line and slice response, excluding preparation, gain, leakage and corruption. Multiply each sequence statistic by its Q before squaring for the regime check only. The largest ratio of regime statistic to its corresponding ceiling must be at most one on each axis. The pooled statistic must also meet its ceiling on every axis. All comparisons are inclusive on unrounded values. Reward is 1.0 exactly when all execution, interface, native, safety and accuracy requirements pass together, otherwise 0.0.
''')
