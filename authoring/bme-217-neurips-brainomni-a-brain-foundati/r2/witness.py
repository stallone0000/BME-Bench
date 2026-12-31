import torch, json
from run import run
import verifier as v
import generator as g
from pathlib import Path
original=json.loads(Path('/original.json').read_text())
rec=g.generate_scored_suite()[0]['recordings'][0]
p=rec['p']
z,w=run(p)
m=v.compute_metrics(p,rec['truth'],z,w,v.RVQ(),torch.hamming_window(512))
expected=next(c['details']['metrics'] for c in original['cases'] if c['name']==rec['truth']['id'])
print('Archived reward',original['reward'],rec['truth']['id'],expected)
print('Replayed',m)
assert {k:round(n,6) for k,n in m.items()}==expected
print('All five match at archived precision')
