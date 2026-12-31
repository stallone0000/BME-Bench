from compare import *
from statistics import mean
import ast
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
s=(here/'medium.py').read_text()
groups=ast.literal_eval(s.split('REGIME_BLOCKS = ')[1].split('WALL_LIMIT_SEC')[0].strip())
def subset(name):
    r=json.loads((here/name/'results.json').read_text())
    measures=[[c['metrics'] for c in r['cases'] if c['family']==f'block{b}'] for b in range(1,6)]
    return {k:{m:mean(x[m] for i in group for x in measures[i-1]) for m in 'ABCDEF'} for k,group in groups.items()}
cal=[subset(name) for name in ('dev','cal2','validation','fresh')]
a=subset('oracle')
gates={}
for k in groups:
    gates[k]={}
    for m in 'ABCDEF':
        est=mean([d[k][m] for d in cal])
        gates[k][m]=round(max(a[k][m]/.843,min(a[k][m]/.773,est/(.818 if k=='pooled' else .805))),6)
for m in 'ABCDEF':
    bound=min((3*gates[x][m]+2*gates[y][m])/5 for x,y in [('low_slip','high_slip'),('mild_attenuation','strong_attenuation'),('high_precision','low_precision')])
    gates['pooled'][m]=min(gates['pooled'][m],round(bound*.994,6))
    assert gates['pooled'][m]>a['pooled'][m]/.85
for row in [a]+cal:
    vals=[100*(1-row[k][m]/gates[k][m]) for k in groups for m in 'ABCDEF']
    print(min(vals),max(vals))
s=s[:s.index('LIMITS =')]+'LIMITS = '+json.dumps(gates,indent=4)+'\n\nREGIME_BLOCKS = '+json.dumps(groups,indent=4)+'\n\n'+s[s.index('WALL_LIMIT_SEC ='):]
s=s.replace('    rng = np.random.default_rng(418297)','    # Prespecified microscope geometry panel, independent of phantom seed.\n    rng = np.random.default_rng(418297)')
s=s.replace('        for idx in range(24):', '        # Two balanced sets of scanner settings, the second reserved for\n        # calibration. Only the first twelve contribute to verification.\n        for idx in range(24):')
(t/'tests/hidden_grader.py').write_text(s)
doc=(here/'medium.md').read_text()
table='\n'.join('| '+s.replace('_',' ').capitalize()+' | '+' | '.join(f'{v:.6f}' for v in row.values())+' |' for s,row in gates.items())
doc=doc[:doc.index('| Pooled')]+table+'\n\n'+doc[doc.index('The host also runs'):]
(t/'environment/CONTRACT.md').write_text(doc)
