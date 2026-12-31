"""Pool pilot cohorts before drawing the independent validation seed."""
from pathlib import Path
import json
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
cohorts=['runs-r2/core_dev','runs-r2/core_cal2','runs-r2/core_cal3','runs-r2/core_cal4',
         'core-pilot/fresh1','core-pilot/holdout2','core-pilot/holdout3','core-pilot/holdout4','core-pilot/holdout5',
         'runs-r2/calibration2','peak-pilot/holdout2','peak-pilot/holdout4']
devs=[json.load(open(A/d/'results.json'))['metrics'] for d in cohorts]
limits={}
for g in devs[0]:
 row=[]
 for key in devs[0][g]:
  # Earlier pilots measured a different jet endpoint. All other metrics are identical.
  vals=[d[g][key]['value'] for d in (devs[:9] if key=='Jet' else devs)]
  target=sum(vals)/len(vals)/(.819 if g=="Pooled" else .805)
  lim=max(vals[0]/.848,min(vals[0]/.762,target))
  row.append(round(lim,7))
  print(g,key,' '.join('%5.2f'%(100*(1-v/row[-1])) for v in vals))
 limits[g]=tuple(row)
p=T/'tests/run_verifier.py'
s=p.read_text()
s=s[:s.index('LIMITS = {')]+'LIMITS = {\n'+''.join(f'    "{k}": {v},\n' for k,v in limits.items() if k!='Pooled')+'}\nPOOLED_LIMITS = '+str(limits['Pooled'])+'\n\n'+s[s.index('SEED = '):]
p.write_text(s)
p=T/'environment/CONTRACT.md'
s=p.read_text().split('| R01 |')[0]
for k,row in limits.items():s+='| '+k+' | '+' | '.join('%.7f'%v for v in row)+' |\n'
p.write_text(s)
