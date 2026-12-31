from metrics import rows
from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
task=a.parents[1]/'tasks'/a.name
p=task/'tests/verify.py'
s=p.read_text()
# Combine two disjoint calibration batches for the expanded development suite.
s=s.replace('TRIPLETS_PER_REGIME = 128','TRIPLETS_PER_REGIME = 256').replace('128 Triplets = 512','256 Triplets = 1024').replace('seed = SEED_BASE + r_idx * 1000 + k','seed = SEED_BASE + (k // 128) * 401962980 + r_idx * 1000 + k % 128')
orig=[line for line in (task/'environment/CONTRACT.md').read_text().splitlines() if line.startswith(('| Pooled |','| Regripping','| Frequent','| Heavy','| Combined'))]
names=[x.split('|')[1].strip() for x in orig]
limits = [[round((u+v)/1.61,4) for u,v in zip(x,y)] for x,y in zip(rows('dev'),rows('fresh'))]
s=s[:s.index('LIMITS = [')]+'LIMITS = [\n'+''.join('    ('+', '.join(f'{v:.4f}' for v in row)+'),\n' for row in limits)+']\n'+s[s.index('POOLED_LIMITS ='):]
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=p.read_text().replace('128 triplets','256 triplets').replace('600 seconds','900 seconds')
for old,name,values in zip(orig,names,limits):
    line='| '+name+' | '+' | '.join(f'{v:.4f}' for v in values)+' |'
    s=s.replace(old,line)
    print(line)
p.write_text(s)
p=task/'task.toml'
p.write_text(p.read_text().replace('= 600.0','= 900.0'))
