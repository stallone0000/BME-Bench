import json,math
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
rows=json.loads((a/'repair3/cal3/results.json').read_text())['cases']
groups=[[0,1],[2,3],[4,5],[6],[7,8,9,10,11],[12]]
limits=[[math.ceil(1.23*max(rows[i]['axes'][j] for i in g)*1e6)/1e6 for j in range(5)] for g in groups]
p=t/'tests/reference.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS=')]+'LIMITS=np.array(['+',\n                 '.join(map(str,limits))+'])\n\n'+s[s.index('def score'):])
p=t/'environment/CONTRACT.md'
lines=p.read_text().splitlines()
for i,line in enumerate(lines):
 if line.startswith('| D < 224, F = 6'):
  for j,values in enumerate(limits):
   lines[i+j]='|'+lines[i+j].split('|')[1]+'| '+' | '.join(f'{v:.6f}' for v in values)+' |'
  break
p.write_text('\n'.join(lines)+'\n')
p=a/'a-controls/strong_competent_baseline/core/panel.cpp'
s=(a/'a-controls/deep1024/core/panel.cpp').read_text()
s=s[:s.index(' double limits')]+' double limits[5][5]='+str(limits[:-1]).replace('[','{').replace(']','}')+';\n'+s[s.index(' auto L='):]
p.write_text(s[:s.rindex('   double val=objective(loss);')]+(a/'repair3/refit').read_text())
