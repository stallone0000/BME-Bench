from pathlib import Path
import json
p=Path('tests/verify_suite.py')
s=p.read_text()
a=Path(__file__).parent
rows=json.loads((a/'limits.json').read_text())
axes='field multicoil image detail noise_gain'.split()
limits={k:dict(zip(axes,v)) for k,v in rows.items()}
pooled=limits.pop('Pooled')
s=s[:s.index('POOLED_CEILINGS =')]+f'POOLED_CEILINGS = {pooled!r}\nREGIME_CEILINGS = {{\n'+''.join(f'    "{name}": {val!r},\n' for name,val in limits.items())+'}\n\n'+s[s.index('MAX_FIELD_ABS ='):]
p.write_text(s.replace('REGIME_CEILINGS[ax]','REGIME_CEILINGS[regime_name][ax]'))
p=Path('environment/CONTRACT.md')
s=p.read_text().split('| Per-scan error')[0]+'''| Per-scan error | Definition |
|---|---|
| Field | sqrt(mean((field−F)²)) over all shots and pixels in M, Hz |
| Multicoil | e(Z,T) |
| Image | e(R(Z),R(T)) |
| Detail | e(D R(Z),D R(T)) |
| Noise gain | sqrt(mean(v)) over all samples and shots |

Each acquisition regime contains fourteen independent scans. The score for a regime is the arithmetic mean of its per-scan errors on each axis. The pooled score is the arithmetic mean of the six regime scores on that axis. These are upper limits.

| Population | Field | Multicoil | Image | Detail | Noise gain |
|---|---:|---:|---:|---:|---:|
'''+''.join('| '+name+' | '+' | '.join(map(str,v))+' |\n' for name,v in rows.items())+'''
Compare without rounding, using inclusive upper bounds. Reward is 1.0 only if all five pooled and all thirty regime inequalities hold and every interface, execution and physical bound passes. Otherwise reward is 0.0.
'''
p.write_text(s)
