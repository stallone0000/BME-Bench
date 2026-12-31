from show import read
from pathlib import Path
import sys,json
t=Path(sys.argv[1])
name=sys.argv[2]
_,scores=read(name)
_,base=read('strong_competent_baseline-dev')
ceil={}
for k in ['Pooled','Drift','Reseating','Impulses','Combined']:
    ceil[k]={}
    for key,x in scores[k].items():
        target = .195 if k!='Pooled' else .18
        limit = round(x/(1-target),4)
        ceil[k][key]=limit
        print(k,key,'val',round(x,4),'ceiling',limit,'baseline',round(base[k][key],4),'FAIL' if base[k][key]>limit else 'ok')
s=t/'tests/workloads.py'
w=s.read_text()
s.write_text(w[:w.index('CEILINGS =')]+'CEILINGS = {\n'+''.join('    "'+k+'": '+json.dumps(d)+',\n' for k,d in ceil.items())+'}\n\n'+w[w.index('REGIMES ='):])
p=t/'environment/CONTRACT.md'
text=p.read_text().split('|---|---:|---:|---:|---:|---:|')[0]+'|---|---:|---:|---:|---:|---:|\n'
for k,row in ceil.items():
    text+='| '+k+' | '+' | '.join(map(str,row.values()))+' |\n'
p.write_text(text)
