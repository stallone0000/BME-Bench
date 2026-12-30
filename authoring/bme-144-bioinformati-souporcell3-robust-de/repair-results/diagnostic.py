import numpy as np
import sys
sys.path[:0] = ['/solution', '/tests']
from hidden_suite import ExperimentSession, build_experiment_specs
import trusted_bridge as bridge
from verify import compute_discovery_metrics, compute_lane_errors
import cluster, consensus
from scipy.optimize import brentq

import cProfile, pstats
prof=cProfile.Profile()
prof.enable()
for spec in build_experiment_specs()[2::3]:
    s=ExperimentSession(spec)
    data, singles, donor=s.build_discovery()
    labels,stats=bridge.project(data,cluster.initialize(**data))
    perm,*_=compute_discovery_metrics(singles,donor,labels,spec.k)
    k=spec.k
    stats={n:np.hstack((x[:,s.w:],np.zeros_like(x[:,:s.w]))) for n,x in stats.items()}
    for lane in range(1,5):
        base,*truth=s.generate_lane(lane)
        query=dict(base,**stats)
        g,p=consensus.resolve(**query)
        def scale(x):
            v=p.copy()
            v[:,k:]*=x
            return v/v.sum(1,keepdims=True)
        def err(x):
            return scale(x)[:,k:].sum()-round(len(p)*query['prior'])
        x=brentq(err,.01,100.)
        vals=[compute_lane_errors(g,scale(b),*truth,perm,k) for b in (1,x)]
        print(spec.exp_id,lane,round(err(1),1),round(x,2),[tuple(round(v[f],4) for f in ['singlet','escape','doublet']) for v in vals],flush=True)
        stats=bridge.transfer(query,p)
prof.disable()
pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(30)
