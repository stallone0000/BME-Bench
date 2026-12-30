from pathlib import Path
import re,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('Dp = {27 + 16i < N for integers i ≥ 0}', 'Dp = {27, 43, 59, …} ∩ [0, N)').replace('Dq = {35 + 16i < N for integers i ≥ 0}', 'Dq = {35, 51, 67, …} ∩ [0, N)')
v=t/'tests/verify_hidden.py'
b=v.read_text()
labels='switch preview full shared moved handoff'.split()
assert len(sys.argv)==13
for i,k in enumerate(labels):
 lo,hi=sys.argv[1+i],sys.argv[7+i]
 assert 0<float(lo)<float(hi)
 s,n=re.subn(r'(?m)^(\| '+k.title()+r' \| [^|]+\| ).*$',rf'\g<1>{lo} | {hi} |',s)
 assert n==1
 it=iter([lo,hi])
 b,n=re.subn('("'+k+'": )[.0-9]+,',lambda m:m[1]+next(it)+',',b)
 assert n==2
v.write_text(b)
p.write_text(s)
