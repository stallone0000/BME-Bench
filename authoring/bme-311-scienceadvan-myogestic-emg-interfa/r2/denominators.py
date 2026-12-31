"""Recreate only target masks to pool independent completed evaluations."""
import sys,json
sys.path.insert(0,'/tests')
from run_verifier import _empty_acc, _accumulate_wearer_metrics
from phantom_sim import REGIMES,generate_live_targets
import numpy as np

counts={}
for seed in sys.argv[1:]:
    acc=_empty_acc()
    for idx,spec in enumerate(REGIMES):
        for w in range(4):
            seq = np.random.SeedSequence([int(seed),idx,w])
            rng=np.random.default_rng(seq.spawn(3)[2])
            y=generate_live_targets(rng,spec)
            _accumulate_wearer_metrics(acc, y, y)
    counts[seed]={k:int(v[1]) for k,v in acc.items()}
print(json.dumps(counts,indent=2))
