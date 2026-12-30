from pathlib import Path
import re, sys
t=Path('../../../tasks')/Path.cwd().parent.name
p=t/'tests/worker.py'
q=t/'environment/CONTRACT.md'
pooled,worst=[[float(x) for x in lst.split(',')] for lst in sys.argv[1:]]
assert len(pooled)==len(worst)==6
s=p.read_text()
for name,arr in [('POOLED',pooled),('WORST',worst)]:
 s=re.sub('^'+name+r'_LIMITS = .*',name+'_LIMITS = dict(zip(AXES, '+str(arr)+'))',s,flags=re.M)
p.write_text(s)
q.write_text(q.read_text().split('| State |')[0]+''.join(f'| {k} | {a} | {b} |\n' for k,a,b in zip('State Response Occupancy Readout Cache Drift'.split(),pooled,worst)))
