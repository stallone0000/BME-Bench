from pathlib import Path
import json,re,sys
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
devs=[json.load(open(A/'runs-r2'/d/'results.json'))['metrics'] for d in sys.argv[1:]]
limits={}
for g in devs[0]:
 row=[]
 for key in devs[0][g]:
  vals=[d[g][key]['value'] for d in devs]
  target=(min(vals)+max(vals))/(2*(.821 if g=='Pooled' else .805))
  lim=max(max(vals)/.849,min(min(vals)/.761,target))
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
