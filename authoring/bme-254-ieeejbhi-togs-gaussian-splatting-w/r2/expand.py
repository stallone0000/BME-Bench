import json
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
p=t/'tests/run_verifier.py'
s=p.read_text().replace('STUDIES_PER_REGIME = 16','STUDIES_PER_REGIME = 32').replace('all 64','all 128')
s=s.replace('seed = SEED_BASE + r_idx * 1000 + s_idx', '''block, offset = divmod(s_idx, 16)
            seed = SEED_BASE + block * '''+str(int(Path('validation-seed').read_text())-4268401)+''' + r_idx * 1000 + offset''')
p.write_text(s)
p=Path('public.py')
p.write_text(p.read_text().replace('16 independent studies','32 independent studies'))
x,y=[json.load(open(f'logs/{n}.json'))['metrics'] for n in ['fast','blind']]
for k in x:
    for m in x[k]:
        x[k][m]={'value':(x[k][m]['value']+y[k][m]['value'])/2}
Path('calibration.json').write_text(json.dumps({'metrics':x},indent=2))
