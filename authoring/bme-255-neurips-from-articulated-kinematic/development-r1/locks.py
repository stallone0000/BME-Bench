from pathlib import Path
import re
pooled = ['0.0151','0.1065','0.00536','0.00256','0.00115']
regime = ['0.01795','0.118','0.00622','0.00304','0.00139']
p=Path('tests/ref_ops.py')
s=p.read_text()
keys='part depth joint velocity acceleration'.split()
for name,vals in [('POOLED',pooled),('REGIME',regime)]:
    value = name+'_CEIL = {\n'+''.join(f'    "{k}": {v},\n' for k,v in zip(keys,vals))+'}'
    s=re.sub(name+r'_CEIL = \{[^}]+\}', value,s)
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s[:s.index('| Pooled |')]+'| Pooled | '+' | '.join(pooled)+' |\n| Every regime | '+' | '.join(regime)+' |\n'
s=s.replace('zero lag, no','zero lag, no').replace('Samples 0 and 75 have no centre\nplanes.', 'Frame 0 contributes to motion at frame 1.\nAll frames count for physical admissibility.').replace('inlier centre in camera c','inlier centre in camera c before label exchange')
p.write_text(s)
