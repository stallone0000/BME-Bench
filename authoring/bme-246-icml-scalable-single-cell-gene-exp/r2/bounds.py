from check import *
import re,math
p=t/'environment/CONTRACT.md'
v=t/'tests/verify.py'
s=(d/'v4/CONTRACT.md').read_text()
q=(d/'v4/verify.py').read_text()
limits=json.loads((d/'v4/limits.json').read_text())
for i,x in enumerate(raw('v4/validation-final1')['Sparse index'][:2]):
    old=limits['Sparse index'][i]
    cutoff=math.ceil(x/.848*1e5)/1e5
    print(old,x,cutoff)
    limits['Sparse index'][i]=cutoff
    s=s.replace(str(old),str(cutoff))
    q=q.replace(str(old),str(cutoff))
p.write_text(s)
v.write_text(re.sub('"CONTRACT.md": "[0-9a-f]+"','"CONTRACT.md": "'+hashlib.sha256(p.read_bytes()).hexdigest()+'"',q))
(d/'limits.json').write_text(json.dumps(limits,indent=2)+'\n')
