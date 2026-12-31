from pathlib import Path
import re
t=Path('tasks')/Path(__file__).parent.name
pool=[.197,.188,.479,.978,.0263]
worst=[.2395,.231,.554,1.253,.0359]
f=t/'tests/grade.py'
s=f.read_text()
for key,arr in [('POOL',pool),('WORST',worst)]:
    s=re.sub('^'+key+' = .*',key+' = np.array('+repr(arr)+')',s,flags=re.M)
f.write_text(s)
f=t/'environment/CONTRACT.md'
s=f.read_text().split('| Loss |')[0].rstrip()+'\n\n| Loss | Pooled maximum | Worst regime maximum |\n|---|---:|---:|\n'
for label,p,w in zip(['Temporal relative error','Spatial map distance','Slope error','Activation error (ms)','Forward error'],pool,worst):
    s+=f'| {label} | {p} | {w} |\n'
f.write_text(s)
