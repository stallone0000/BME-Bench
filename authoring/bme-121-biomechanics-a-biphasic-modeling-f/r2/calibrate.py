import json,sys,math
from pathlib import Path
t=Path(sys.argv[1])
def scores(path):
 return json.load(open('r2/'+path+'/results.json'))['cases'][1:13]
rows=scores('calibration')+[scores('validation')[i] for i in (1,2,4,11)]
groups=['pooled','luminal_capture','outer_capture','rapid_fixation','slow_washout']
limits={}
for g in groups:
 blocks=[row['scores'] for row in rows if g=='pooled' or row['family']==g]
 stats=[sum(v)/len(v) if g=='pooled' else max(v) for v in zip(*blocks)]
 limits[g]=[math.ceil(x/.795*200)/200 for x in stats]
 print(g,stats,limits[g])
p=t/'tests/physics.py'
s=p.read_text()
p.write_text(s[:s.index('limits =')]+'limits = dict('+',\n              '.join(f'{k}={v}' for k,v in limits.items())+')\n'+s[s.index('G=np.array'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
for k,v in limits.items():
 label='Pooled mean' if k=='pooled' else k+' maximum'
 line=next(l for l in s.splitlines() if l.startswith('| '+label+' |'))
 s=s.replace(line,'| '+label+' | '+' | '.join(f'{x:.3f}' for x in v)+' |')
p.write_text(s)
