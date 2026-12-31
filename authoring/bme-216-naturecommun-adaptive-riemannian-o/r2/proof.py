from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
root=here.parents[2]
trial=next(root.glob('synth/harbor-jobs/bme-sol-bme-216-naturecommun-ada-r1-a1-1798703208/*/verifier/results.json'))
old,new=[json.loads(p.read_text()) for p in (trial,here/'r1_verify/results.json')]
def values(d):return {c['name']:c['value'] for c in d['cases'] if 'value' in c}
assert old['reward']==new['reward']==1.
assert old['counts']==new['counts']
assert all(old[k]==new[k] for k in ('block_means','regime_means'))
assert len(values(old))==36
delta=max(abs(v-values(new)[k]) for k,v in values(old).items())
assert delta<1e-14
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((here.parent/'a-controls/r1_winner').glob('*.py'))}
print(json.dumps(dict(harbor_results=str(trial.relative_to(root)),max_abs_diff=delta,files=files,counts=new['counts']),indent=2))
