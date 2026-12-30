"""Re-estimate means using every complete nineteen-panel calibration run."""
import json,re
from pathlib import Path
data=json.loads(Path('calibration-metrics.json').read_text())
data.append(json.loads(Path('expanded/unseen/results.json').read_text())['metrics'])
caps={}
for r in data[0]:
    caps[r]={}
    for k in data[0][r]:
        v=[x[r][k] for x in data]
        target=.816 if r=='pooled' else .805
        cap=round(sum(v)/len(v)/target,6)
        caps[r][k]=cap
        print(r,k,cap,*(round((1-y/cap)*100,3) for y in v))
        assert .76<=v[0]/cap<=.85
t=Path('../../../tasks',Path.cwd().parent.name)
rows='\n'.join('| '+r+' | '+' | '.join(map(str,v.values()))+' |' for r,v in caps.items())
p=t/'tests/sim.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS =')]+'LIMITS = '+json.dumps(caps,indent=4)+'\n\n'+s[s.index('# Each row'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(re.sub(r'LIMIT_ROWS|\| wash .*?\| pooled [^\n]+',rows,s,flags=re.S))
