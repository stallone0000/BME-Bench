from pathlib import Path
import sys,json,statistics
root=Path('../../../tasks')/Path.cwd().parent.name
records=[json.load(open(label+'.json'))['summary'] for label in sys.argv[1:]]
data=[dict(s['regime_means'],Pooled=list(s['pooled_means'].values())) for s in records]
limits={}
for reg in data[0]:
    row=[]
    for i in range(6):
        vals=[d[reg][i] for d in data]
        center=statistics.mean(vals)
        target=center/(.801 if reg!='Pooled' else .814)
        target=max(vals[0]/.836,min(vals[0]/.776,target))
        if reg=='Pooled':
            target=min(target,statistics.mean(x[i] for x in limits.values())*.985)
        # Preserve the entire calibration envelope when feasible.
        low,high=max(vals)/.8497,min(vals)/.7603
        target=max(low,min(high,target)) if low<=high else .5*(low+high)
        row.append(round(target,6))
        print('%s %d'%(reg,i), ' '.join('%+.2f'%((1-y/row[-1])*100) for y in vals))
    limits[reg]=tuple(row)
Path('limits.md').write_text(''.join('|'+k+'|'+''.join(f'{y:.6f}|' for y in x)+'\n' for k,x in limits.items()))
v=root/'tests/verify.py'
s=v.read_text()
s=s[:s.index('CEILINGS = ')]+'CEILINGS = {\n'+''.join(f'    "{k}": {x},\n' for k,x in limits.items())+'}\n\n'+s[s.index('# Regime physics'):]
v.write_text(s)
