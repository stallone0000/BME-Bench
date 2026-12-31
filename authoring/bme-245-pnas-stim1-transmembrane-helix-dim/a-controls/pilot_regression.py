import sys,json
sys.path[:0]=['/tests','/workspace']
import legacy
from run_verifier import score_predictions
from physics_gen import compute_c_star
from driver import run
import numpy as np
out={}
for seed in (176503981,3482094559):
    legacy._MASTER_SEED=seed
    data=legacy.generate_full_eval_dataset()
    p=data['p_true']
    rho=p*(1-p)*data['pi_true']
    stock=np.array([4+np.bincount(ids-20,minlength=380) for ids in data['ids']])
    cap=2.5*stock/stock.sum(1,keepdims=True)
    truth=dict(p_int=p,pi=data['pi_true'],rho=rho/rho.sum((1,2),keepdims=True),cap=cap,
               c_star=np.array([compute_c_star(u,v) for u,v in zip(p,cap)]))
    y=np.stack([run(*a) for a in zip(*(data[k] for k in ['cv','exposure','counts','ids','ends']))])
    scored=score_predictions(y,truth)
    assert scored['bad_validity']==scored['bad_budget']==0
    losses=np.array(list(scored['sq'].values())).T
    group=data['regimes']
    out[seed]=[np.sqrt(losses.mean(0)).tolist()]+[np.sqrt(losses[group==i].mean(0)).tolist() for i in range(6)]
    print(seed,np.round(out[seed],7),file=sys.stderr,flush=True)
print(json.dumps(out))
