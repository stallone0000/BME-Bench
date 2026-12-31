from pathlib import Path
import sys
d=Path(__file__).resolve().parent
task=d.parents[2]/'tasks'/d.parent.name
labels='Skin Detail Target Mask Area Trend'.split()
units=['mm']*4+['percentage points']*2
axes=[x.lower() for x in labels]
pool,cap=sys.argv[1:7],sys.argv[7:]
assert len(pool)==len(cap)==6
p=task/'tests/grader.py'
s=p.read_text()
def write_limits(name,vals):
    return name+' = {\n'+''.join(f'    "{k}": {v},\n' for k,v in zip(axes,vals))+'}\n'
s=s[:s.index('POOLED_LIMITS =')]+write_limits('POOLED_LIMITS',pool)+write_limits('REGIME_LIMITS',cap)+s[s.index('MAX_RSS_MIB ='):]
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=p.read_text()
table='| Error | Pooled limit | Each regime limit |\n|---|---:|---:|\n'
table+='\n'.join(f'| {name} ({u}) | {a} | {b} |' for name,u,a,b in zip(labels,units,pool,cap))
s=s[:s.index('respective limits.')+18]+'\n\n'+table+'\n\n'+s[s.index('Four additional courses'):]
p.write_text(s)
