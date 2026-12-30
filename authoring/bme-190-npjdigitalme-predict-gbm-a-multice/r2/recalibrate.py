from measure import *
from pathlib import Path
import json,ast,re
a=r.parent
t=a.parents[1]/'tasks'/a.name
dev,cal=get('repaireddev'),get('repairedcal')
p=t/'tests/b_metrics.py'
s=(r/'interim/b_metrics.py').read_text()
caps={}
for k in dev['aggregates']:
    row=caps[k]={}
    for metric,d in dev['aggregates'][k]['means'].items():
        c=cal['aggregates'][k]['means'][metric]
        q=(d+c)/2
        # Include protocol strata from both additional calibration populations.
        # The old fit gives a relative reference for variation in the caseload.
        mid=sum(get(n)['aggregates'][k]['means'][metric] for n in ('interim/dev1','interim/fresh1'))/2
        pri=sum(get(n)['aggregates'][k]['means'][metric] for n in ('othercal','preliminary/fresh1'))/2
        estimate=q*(.5+.5*pri/mid)
        cap=estimate/(.818 if k=='Pooled' else .802)
        cap=max(d/.835,min(d/.775,cap))
        if k=="Resection" and metric=="log_volume_change":cap=.01455
        if k=="Compound" and metric=="target_displacement_mm":cap=.2085
        if k=="Distortion" and metric=="target_displacement_mm":cap=.167
        if k=="Distortion" and metric=="recurrence_transport":cap=.0291
        row[metric]=float('%.4g'%cap)
        print(k,metric,round(d,6),round(c,6),row[metric],round(100*(1-d/row[metric]),2),round(100*(1-c/row[metric]),2))
for metric,cap in caps['Pooled'].items():
    print('pooled slack',metric,sum(row[metric] for k,row in caps.items() if k!='Pooled')/4-cap)
def stats(d):
    rows=[x['details'] for x in d['cases'] if x['details'].get('safeguards')]
    import math
    for h in (.36,.38,.4,.42,.44,.46,.48):
        print('patient',h,max(math.hypot(x['safeguards']['max_cov_err']/.045,x['metrics']['target_displacement_mm']/h) for x in rows))
    print(safeguards(d))
for d in (dev,cal): stats(d)
if len(sys.argv)==1: exit()
for metric,cap in caps['Pooled'].items():
    assert cap<sum(row[metric] for k,row in caps.items() if k!='Pooled')/4
s=s[:s.index('CEILINGS = ')]+'CEILINGS = '+json.dumps(caps,indent=4)+s[s.index('\n\nSAFEGUARD_MAX_DISP_MM'):]
p.write_text(s.replace('SAFEGUARD_TARGET_MM = 0.49','SAFEGUARD_TARGET_MM = '+sys.argv[1]))
p=t/'environment/CONTRACT.md'
s=(r/'interim/CONTRACT.md').read_text()
table=s[:s.index('| Pooled |')]
for name,row in caps.items():
    table+='| '+name+' | '+' | '.join(map(str,row.values()))+' |\n'
p.write_text(table+s[s.index('\nUse the baseline brain'):].replace('T/0.49','T/'+sys.argv[1]))
(r/'fresh.py').write_text((t/'tests/b_grader.py').read_text().replace('MASTER_SEED = 684127','MASTER_SEED = 812953643'))
