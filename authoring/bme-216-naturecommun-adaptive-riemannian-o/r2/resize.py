from compare import *
from statistics import mean
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
groups=dict(pooled=[1,2,3,4,5],low_slip=[1,2,4],high_slip=[3,5],strong_attenuation=[2,5],mild_attenuation=[1,3,4],high_precision=[1,2,3],low_precision=[4,5])
s=(here/'large.py').read_text()
s=s.replace('120-pair schedule: 5 blocks x 24','60-pair schedule: 5 blocks x 12').replace('            seed = 1820310','            if idx >= 12:\n                continue\n            seed = 1820310')
s=s.replace('== 120)','== 60)').replace('}/120,','}/60,').replace('if len(block_metrics[b]) == 24:', 'if len(block_metrics[b]) == 12:')
s=s.replace('replay_ids = [61, 105]', 'replay_ids = [30, 55]').replace('all 36 regime','all 42 regime')
def subset(name):
    r=json.loads((here/name/'results.json').read_text())
    measures=[[c['metrics'] for c in r['cases'] if c['family']==f'block{b}'] for b in range(1,6)]
    return {k:{m:mean(x[m] for i in group for x in measures[i-1][:(12 if name=='dev' else 24)]) for m in 'ABCDEF'} for k,group in groups.items()}
a,b,c=[subset(name) for name in ('dev','cal2','validation')]
gates={}
for k in groups:
    gates[k]={}
    for m in 'ABCDEF':
        est=mean([a[k][m],b[k][m],c[k][m]])
        gates[k][m]=round(max(a[k][m]/.843,min(a[k][m]/.767,est/(.821 if k=='pooled' else .805))),6)
for m in 'ABCDEF':
    bound=min((3*gates[x][m]+2*gates[y][m])/5 for x,y in [('low_slip','high_slip'),('mild_attenuation','strong_attenuation'),('high_precision','low_precision')])
    gates['pooled'][m]=min(gates['pooled'][m],round(bound*.985,6))
    assert gates['pooled'][m]>a['pooled'][m]/.85
for row in [a,b,c]:
    vals=[100*(1-row[k][m]/gates[k][m]) for k in groups for m in 'ABCDEF']
    print(min(vals),max(vals))
s=s[:s.index('LIMITS =')]+'LIMITS = '+json.dumps(gates,indent=4)+'\n\nREGIME_BLOCKS = '+json.dumps(groups)+'\n\n'+s[s.index('WALL_LIMIT_SEC ='):]
(t/'tests/hidden_grader.py').write_text(s)
doc=(here/'large.md').read_text().replace('five acquisition regimes with 24','five acquisition blocks with 12')
doc=doc[:doc.index('For each metric take')] + '''For each metric take the arithmetic mean of the individual pair scores within each block. Pooled is the equally weighted average of all five block means. Six overlapping acquisition regimes each have independent ceilings. Each regime score is the equally weighted average of the block means listed below.

* Low slip covers Expansion, Chromatic and Blur. High slip covers Axial and Combined.
* Strong attenuation covers Chromatic and Combined. Mild attenuation covers Expansion, Axial and Blur.
* High precision covers Expansion, Chromatic and Axial. Low precision covers Blur and Combined. Precision refers to ordinary bead localization.

Every entry is an inclusive upper bound on the corresponding unrounded value. Each pair must also pass every hard check.

''' +doc[doc.index('| Scope'):]
table='\n'.join('| '+s.replace('_',' ').capitalize()+' | '+' | '.join(f'{v:.6f}' for v in row.values())+' |' for s,row in gates.items())
doc=doc[:doc.index('| Pooled')]+table+'\n\n'+doc[doc.index('The host also runs'):]
(t/'environment/CONTRACT.md').write_text(doc)
