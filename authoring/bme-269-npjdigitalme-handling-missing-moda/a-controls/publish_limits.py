from pathlib import Path
import json
import statistics

here = Path(__file__).resolve().parent
task = here.parents[2]/'tasks'/here.parent.name
limits=json.loads((here/'caps.json').read_text())
assert all(limits['pooled'][f]<statistics.mean(d[f] for k,d in limits.items() if k!='pooled') for f in limits['pooled'])
p=task/'tests/verify.py'
s=p.read_text()
regimes = {k:v for k,v in limits.items() if k!='pooled'}
s=s[:s.index('POOLED_LIMITS =')]+'POOLED_LIMITS = '+json.dumps(limits['pooled'],indent=4)+'\n\nREGIME_LIMITS = '+json.dumps(regimes,indent=4)+'\n\n'+s[s.index('WALL_LIMIT_SEC ='):]
p.write_text(s.replace('REGIME_LIMITS.items()', 'REGIME_LIMITS[rname].items()'))
p=task/'environment/CONTRACT.md'
s=p.read_text()
table=['| Maximum error | Preserve | Repair | Focal | Survival | Withdrawal |','|---|---:|---:|---:|---:|---:|']
for name,row in limits.items():
    table.append('| '+name.title()+' | '+' | '.join(f'{x:.5f}' for x in row.values())+' |')
s=s[:s.index('unrounded values.')]+'''unrounded values. Each error must be less than or equal to the corresponding entry in its row.

'''+'\n'.join(table)+'\n\n'+s[s.index('Reward is'):]
p.write_text(s)
