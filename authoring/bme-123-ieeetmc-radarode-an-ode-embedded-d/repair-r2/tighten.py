"""Recalibrate improved timing and waveform estimates without relaxing any ceiling."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
T=D.parents[2]/'tasks'/D.parent.name
prior=json.loads((D/'prior/limits.json').read_text())
panels=json.loads((D/'estimates/analysis.json').read_text())
new={}
for r,row in prior.items():
    new[r]={}
    for axis,cap in row.items():
        v=[p[r][axis] for p in panels.values()]
        target=min(cap, (min(v)+max(v))/1.60, min(v)/0.762)
        bound=float(f'{target:.4g}')
        assert bound<=cap and min(v)/bound>=.76 and max(v)/bound<=.85
        new[r][axis]=bound
(T/'tests/limits.json').write_text('{\n'+',\n'.join('    '+json.dumps(k)+': '+json.dumps(v)for k,v in new.items())+'\n}\n')
p=T/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('| Recovery |')]+''.join('| '+r+' | '+' | '.join(map(str,row.values()))+' |\n' for r,row in new.items())+'\n'+s[s.index('Reward is'):]
p.write_text(s)
