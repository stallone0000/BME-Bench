from check import here,axes
from pathlib import Path
import re
t=here.parents[3]/'tasks'/here.parents[1].name
v=t/'tests/run_eval.py'
p=t/'environment/CONTRACT.md'
limits={
    "pooled":[.183,.087,.0335,.325,.193],
    "R01":[.176,.084,.0328,.325,.190],
    "R02":[.190,.090,.035,.335,.205],
    "R03":[.190,.090,.035,.332,.203],
    "R04":[.199,.093,.0356,.334,.198],
}
s=v.read_text()
s=s[:s.index('CEIL')]+s[s.index('METRICS ='):]
s=s.replace('MAX_RSS_MIB =', '''# Axis order follows METRICS. Each column is a separate mandatory gate.
CEILINGS = {
'''+''.join(f'    "{k}": dict(zip(METRICS, {tuple(l)}, strict=True)),\n' for k,l in limits.items())+'}\nMAX_RSS_MIB =')
s=s.replace('{"pooled": CEIL_POOLED, "regime": CEIL_REGIME, "drift": CEIL_DRIFT}', 'CEILINGS').replace('CEIL_DRIFT if reg_id == "R01" else CEIL_REGIME','CEILINGS[reg_id]').replace('CEIL_POOLED[m]',"CEILINGS['pooled'][m]")
s=s.replace('    # Rotate abundance','    # Rotate abundance').replace('import os\n','')
s=s.replace('in_hashes = {k: sha256_bytes(v.tobytes())','in_hashes = {k: (v.shape, v.dtype, sha256_bytes(v.tobytes()))').replace('if sha256_bytes(kwargs[k].tobytes()) != expected_h:', 'if (kwargs[k].shape, kwargs[k].dtype, sha256_bytes(kwargs[k].tobytes())) != expected_h:')
s=s.replace('    h.update(b"train=" + (b"1" if model.training else b"0"))','    for child in model.modules():\n        h.update(b"train=" + (b"1" if child.training else b"0"))')
v.write_text(s)
doc=p.read_text().split('The drift column')[0]
doc+='''Each column below gives the five ceilings for the indicated average.
Drift means condition-dependent capture drift, Ambient means high ambient
contamination, Prevalence means uneven processing group prevalence, and
Dropout means dropout with overdispersion.

| Error | Pooled | Drift | Ambient | Prevalence | Dropout |
|---|---:|---:|---:|---:|---:|
'''
for i,m in enumerate(axes):
    doc+='| '+m+' | '+' | '.join(str(x[i]) for x in limits.values())+' |\n'
p.write_text(doc)
