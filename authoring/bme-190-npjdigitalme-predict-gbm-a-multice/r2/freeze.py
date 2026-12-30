from pathlib import Path
import json,ast,subprocess,hashlib
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
dev,cal=[json.loads((r/name/'results.json').read_text())['aggregates'] for name in ('devcal','othercal')]
p=t/'tests/b_metrics.py'
s=p.read_text()
caps={}
for k in dev:
    row=caps[k]={}
    for metric,d in dev[k]['means'].items():
        c=cal[k]['means'][metric]
        cap=(d+c)/2/(.814 if k=='Pooled' else .801)
        cap=max(d/.847,min(d/.763,cap))
        if metric=='log_volume_change' and k=='Resection': cap=.01613
        if metric=='target_displacement_mm' and k=='Compound': cap=.248
        row[metric]=float('%.4g'%cap)
        print(k,metric,round(d,6),round(c,6),row[metric],round(100*(1-d/row[metric]),2),round(100*(1-c/row[metric]),2))
for metric,cap in caps['Pooled'].items():
    assert cap < sum(row[metric] for k,row in caps.items() if k!='Pooled')/4
s=s[:s.index('CEILINGS = ')]+'CEILINGS = '+json.dumps(caps,indent=4)+s[s.index('\n\nSAFEGUARD_MAX_DISP_MM'):]
s=s.replace('DISP_MM = 25.0','DISP_MM = 20.0').replace('TRIP_MM = 0.045','TRIP_MM = 0.038').replace('COV_ERR = 0.045','COV_ERR = 0.04').replace('J_MAX = 2.25','J_MAX = 2.2')
p.write_text(s)
subprocess.run(['python3',str(r/'contract.py')],check=True)
(r/'fresh.py').write_text((t/'tests/b_grader.py').read_text().replace('MASTER_SEED = 684127','MASTER_SEED = 420785913'))
