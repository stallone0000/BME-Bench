from pathlib import Path
import re,sys
p=Path('tests/workloads.py')
s=p.read_text()
c=Path('environment/CONTRACT.md')
doc=c.read_text()
for i,metric in enumerate(['source','volume','structure','active','quiet']):
    pool,reg=sys.argv[1+i],sys.argv[6+i]
    parts=s.split('"'+metric+'": ')
    assert len(parts)==3
    s=parts[0]+'"'+metric+'": '+pool+parts[1][parts[1].index(','):]+'"'+metric+'": '+reg+parts[2][parts[2].index(','):]
    doc,n=re.subn(r'(?m)^(\| '+metric.capitalize()+r' \| [^|]+\| ).*$',lambda m:m[1]+pool+' | '+reg+' |',doc)
    assert n==1
p.write_text(s)
c.write_text(doc)
