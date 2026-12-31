from pathlib import Path
import re
here = Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
v=root/'tests/verify.py'
c=root/'environment/CONTRACT.md'
pooled=[.58, .076, 1.74, .326, .342]
caps=[.735, .097, 2.2, .425, .415]
safety=[3.75,11,2,3.95]
text=c.read_text()
it=iter(zip(pooled,caps))
text=re.sub(r'(?m)^(\| [^|]+ \|) [0-9.]+ \| [0-9.]+ \|$',lambda m: m[1]+' %s | %s |'%next(it),text)
for i,pattern in enumerate(['travel of every motor at most ', 'instantaneous P at most ', ' mm and A at most ', 'change per motor at most ']):
    text=re.sub('('+pattern+')[0-9.]+',lambda m:m[1]+str(safety[i]),text)
c.write_text(text)
s=re.sub('LIMIT = .*','LIMIT = '+str(pooled),v.read_text())
s=re.sub('CAP = .*','CAP = '+str(caps),s)
s=re.sub('np.array\\(peak\\) <= \\[.*?\\]', 'np.array(peak) <= '+str(safety),s)
v.write_text(s)
(here/'fresh.py').write_text(s.replace('1591037','582417609'))
