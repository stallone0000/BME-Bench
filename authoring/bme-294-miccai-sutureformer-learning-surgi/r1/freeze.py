import json
from pathlib import Path
root=Path(__file__).parent
def read(name):
    obj=json.load(open(root/name/'results.json'))['summary']
    return {'pooled':obj['pooled'],**{k:v['means'] for k,v in obj['regimes'].items()}}
a=read('devcal')
b=read('secondcal')
limits={}
for key,d in a.items():
    limits[key]={m:round((d[m]+b[key][m])/2/(.818 if key=='pooled' else .803),4) for m in d}
print(limits)
p=Path("environment/CONTRACT.md")
s=p.read_text().replace('384 movies','768 movies')
s+='''Regimes describe the dominant mechanical response. The regime label is hidden. ADE, landing and advance are in pixels, velocity in pixels/frame, acceleration in pixels/frame² and Brier is unitless.

| Scope | ADE | Landing | Advance | Velocity | Acceleration | Brier |
|---|---:|---:|---:|---:|---:|---:|
'''
for key,d in limits.items():
    s+='| '+key.replace('_',' ').capitalize()+' | '+' | '.join(f'{v:.4f}' for v in d.values())+' |\n'
p.write_text(s)
p=Path("tests/metrics.py")
s=p.read_text()
s=s[:s.index('POOLED_CEILINGS')]+'POOLED_CEILINGS = '+json.dumps(limits.pop('pooled'),indent=4)+'\n\nREGIME_CEILINGS = '+json.dumps(limits,indent=4)+'\n\n'+s[s.index('REPLAY_TOL_PX'):]
p.write_text(s)
p=Path("tests/verify.py")
s=p.read_text().replace('384-movie','768-movie').replace('1536','3072').replace('192 mixed','384 mixed').replace('384 movies','768 movies').replace('REGIME_CEILINGS.items()', 'REGIME_CEILINGS[spec.name].items()')
s=s.replace('batches = make_regime_schedule(r_idx, movies_per_regime=384, batch_size=8)', '''batches = []
            for panel_seed in (31947207, 489583751):
                batches.extend(make_regime_schedule(r_idx, panel_seed))''')
p.write_text(s)
p=Path("tests/phantom_sim.py")
s=p.read_text().replace('regime_idx: int, movies_per_regime','regime_idx: int, panel_seed: int, movies_per_regime').replace('31947207 + 997','panel_seed + 997')
p.write_text(s)
