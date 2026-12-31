"""Extend calibration for the sparse-index lineage axis only."""
from check import *
import re
values=[raw(run)['Sparse index'][0] for run in ['calibrate','calibrate2','v1/validation1','v2/fresh1','v3/holdout1']]
cutoff=round((min(values)+max(values))/1.61,5)
limits['Sparse index'][0]=cutoff
p=t/'environment/CONTRACT.md'
v=t/'tests/verify.py'
p.write_text((d/'v3/CONTRACT.md').read_text().replace('0.02316',str(cutoff)))
s=(d/'v3/verify.py').read_text().replace('0.02316',str(cutoff))
s=re.sub('"CONTRACT.md": "[0-9a-f]+"','"CONTRACT.md": "'+hashlib.sha256(p.read_bytes()).hexdigest()+'"',s)
v.write_text(s)
(d/'limits.json').write_text(json.dumps(limits,indent=2)+'\n')
print(values,cutoff,[100*(1-v/cutoff) for v in values])
