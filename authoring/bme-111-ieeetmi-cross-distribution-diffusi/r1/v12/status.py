from pathlib import Path
import json
import tables
author=Path(__file__).resolve().parents[1]
s=json.loads((author/'r1/A-STATUS.json').read_text())
data=tables.data
ora=[data[k] for k in tables.labels if k.startswith("timing_")]
elapsed=max(c['elapsed'] for c in ora)
from statistics import mean
margins=[]
for group in [ora[:1],[data[k] for k in tables.validation]]:
    for gate in group[0]['gates']:
        func=mean if gate['family']=='pooled' else max
        margins.append(100*(1-max(func(c['scores'][gate['name']]) for c in group)/gate['limit']))
assert min(margins)>=15 and max(margins)<=24 and elapsed<600/4
s.update(status='ready_for_b',round=1,real_system_mechanisms=[
    'Chronological two-reservoir detector persistence across paired sections and epochs',
    'Pulse-dependent spectral transmission, bias and view drift',
    'Irrevocable baseline commitment before sparse contrast acquisition',
    'Frozen guided image prior after every fidelity update',
    'Full-grid fan-beam projection and transpose checks at every stage'],
    wrong_controls_failed=6,strong_baseline_failed_regimes=4,strong_baseline_failed_families=4,
    strong_baseline_failed_pooled_axes=sum(c['family']=='pooled' for c in data['strong_competent_baseline']['errors']),
    verifier_cases=38,dev_seed=792511,validation_seeds=[int((author/'r1'/n).read_text()) for n in ('fresh-seed','second-seed','third-seed','fourth-seed')],
    rewards={label:d['reward'] for label,d in data.items()},
    sequential_oracle_max_sec=round(elapsed,4),task_timeout_multiple=round(600/elapsed,3),
    headroom_scope='Dev and maximum validation error per statistic over four held-out suites',
    binding_headroom_pct=[round(min(margins),3),round(max(margins),3)],
    deterministic_repeats=True,receipts='r1/',public_handoff='PUBLIC-HANDOFF.md')
s['rewards']={k:float(v) for k,v in s['rewards'].items()}
(author/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
