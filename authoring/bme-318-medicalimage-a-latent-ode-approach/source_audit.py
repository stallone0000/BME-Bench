import ast,json
from pathlib import Path
repo = Path('upstream-repo/src/cardiac_latent_ode')
dst = Path('../../tasks')/json.load(open('seed_spec.json'))['task_id']/'environment'
def get(path, name):
    return next(node for node in ast.parse(path.read_text()).body if getattr(node,'name',None)==name)
for original, subset, names in [
    ('model/modules.py','modules.py','init_weights PhaseWarpModule ODEFunc'),
    ('model/spiral_conv.py','graph.py','SpiralConv'),
    ('trainer/metrics.py','measures.py','second_difference reconstruction_metric_sums'),
    ('utils/mesh_processing.py','measures.py','_polyline_length_bvtc')]:
    for name in names.split():
        a,b=get(repo/original,name),get(dst/subset,name)
        assert ast.dump(a)==ast.dump(b)
        print(f'{original}:{a.lineno}-{a.end_lineno} = {subset}:{b.lineno}-{b.end_lineno} {name}')
