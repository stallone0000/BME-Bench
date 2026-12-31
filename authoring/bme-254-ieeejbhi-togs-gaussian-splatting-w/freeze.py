from pathlib import Path
p=Path(__file__).resolve()
t=p.parents[2]/'tasks'/p.parent.name
pooled=[.041,.098,.17,.0375,.0605,.00457]
maxima=[.052,.1215,.217,.04745,.077,.00604]
small=[.0516,.092]
v=t/'tests/verify.py'
s=v.read_text().replace('COUNT = 6','COUNT = 10')
import re
s=re.sub('POOL = .*','POOL = np.array('+str(pooled)+')',s)
s=re.sub('MAX = .*','MAX = np.array('+str(maxima)+')',s)
v.write_text(s.replace('[.055,.072]',str(small)))
c=t/'environment/CONTRACT.md'
s=c.read_text().replace('contains six','contains ten').replace('its six','its ten')
lines=s.splitlines()
for j in range(6):
    i=lines.index('|---|---:|---:|')+1+j
    lines[i]='|'+lines[i].split('|')[1]+'|'+str(pooled[j])+'|'+str(maxima[j])+'|'
s='\n'.join(lines)+'\n'
s=s.replace('0.055 and the regime shift limit is\n0.072',str(small[0])+' and the regime shift limit is\n'+str(small[1]))
s=s.replace('and fewer independent shifts to estimate.', 'and less information about the passage during weak exposures.')
c.write_text(s)
