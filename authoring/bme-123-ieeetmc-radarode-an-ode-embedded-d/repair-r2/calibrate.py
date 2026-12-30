"""Transform the eight-panel calibration means into the public limits."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[2]/'tasks'/D.parent.name
data=json.loads((D/'calibration_r2_results.json').read_text())
means=data['cal_mean']
new={}
for regime,row in means.items():
    if regime.startswith('Late'):
        continue
    new[regime]={}
    for axis,mean in row.items():
        observations=[panel[regime][axis] for panel in data['cal_panels'].values()]
        assert abs(sum(observations)/8-mean)<1e-12
        target=0.20 if axis in ('R','RR','T') else 0.195
        if regime == "Recovery": target=0.18
        if regime == "Long dense": target=0.19
        new[regime][axis]=float(f'{mean/(1-target):.4g}')
assert len(new)==13
(T/'tests/limits.json').write_text('{\n'+',\n'.join('    '+json.dumps(k)+': '+json.dumps(v)for k,v in new.items())+'\n}\n')
p=T/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('| Recovery |')]+''.join('| '+r+' | '+' | '.join(map(str,row.values()))+' |\n' for r,row in new.items())+'\n'+s[s.index('Reward is'):]
p.write_text(s)
