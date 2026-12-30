from pathlib import Path
import sys
root=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name
f=root/'tests/run_eval.py'
s=f.read_text()
doc=root/'environment/CONTRACT.md'
m='Identity State Context Expression Contrast'.split()
pooled=sys.argv[1:6]
regime=sys.argv[6:]
assert len(pooled)==len(regime)==5
d=doc.read_text().split('| Identity |')[0]
a=s[:s.index('CEIL_POOLED =')]
for name,values in [('POOLED',pooled),('REGIME',regime)]:
 a+='CEIL_'+name+' = {\n'
 for metric,val in zip(m,values):
  a+=f'    "{metric}": {float(val)},\n'
 a+='}\n'
for metric,p,r in zip(m,pooled,regime): d+=f'| {metric} | {float(p)} | {float(r)} |\n'
doc.write_text(d)
f.write_text(a+s[s.index('METRICS ='):])
