import json,re,sys
from pathlib import Path
t=Path('../../../tasks',Path.cwd().parent.name)
data=[json.load(open(name+'/results.json'))['metrics'] for name in sys.argv[1:]]
caps={}
for r in data[0]:
    caps[r]={}
    for k in data[0][r]:
        v=[x[r][k] for x in data]
        lo,hi=min(v),max(v)
        target=.818 if r=='pooled' else .805
        cap=round((lo+hi)/2/target,6)
        caps[r][k]=cap
        print(r,k,cap,*(round((1-y/cap)*100,3) for y in v))
rows='\n'.join('| '+r+' | '+' | '.join(map(str,v.values()))+' |' for r,v in caps.items())
p=t/'tests/sim.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS =')]+'LIMITS = '+json.dumps(caps,indent=4)+'\n\n'+s[s.index('# Each row'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(re.sub(r'LIMIT_ROWS|\| wash .*?\| pooled [^\n]+',rows,s,flags=re.S))
