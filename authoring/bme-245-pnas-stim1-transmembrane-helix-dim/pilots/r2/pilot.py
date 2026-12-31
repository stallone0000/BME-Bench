import sys,json
sys.path[:0]=['/tests','/workspace']
from run_verifier import score_predictions
from physics_gen import generate_full_suite
from driver import run
import numpy as np
out={}
for seed in [176503981,2026123047]:
    batch=generate_full_suite(seed)
    y=np.stack([run(*a) for a in zip(*batch['inputs'].values())])
    losses=np.array(list(score_predictions(y,batch['truth'])['sq'].values())).T
    group=batch['truth']['regime_id']
    settings=np.empty_like(group)
    settings[np.random.default_rng(seed).permutation(group.size)]=np.arange(group.size)%6
    out[seed]=[np.sqrt(losses.mean(0)).tolist()]+[np.sqrt(losses[g==i].mean(0)).tolist() for g in (group,settings) for i in range(6)]
    print(seed,np.round(out[seed],7),file=sys.stderr,flush=True)
print(json.dumps(out))
