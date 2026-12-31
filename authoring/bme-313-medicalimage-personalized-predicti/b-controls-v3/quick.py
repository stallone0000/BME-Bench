import sys,time; sys.path.insert(0,'/tests'); sys.path.insert(0,'/workspace')
import numpy as np, hidden_gen as h, grade as g
import scan, glioma, losses
c=h.generate_hidden_cohort()
idx=[int(a) for a in sys.argv[1].split(',')]
M=[]
for i in idx:
    s=c[i]; t=time.time()
    th,fr,_,cnt,_,mut=g.run_one_subject(scan,glioma,losses,s)
    th=np.asarray(th,float); fr=np.asarray(fr)
    err=float(np.max(np.abs(fr-h.replay_pde(s.phi,s.P,th))))
    m=g.compute_metrics(s,th); M.append([m[k] for k in g.METRIC_KEYS])
    print(s.subject_id, f"{time.time()-t:.1f}s rep={err:.1e}", {k:round(v,4) for k,v in m.items()}, cnt, flush=True)
print("mean",np.mean(M,0).round(5))
print("ceil",[g.POOLED_CEILINGS[k] for k in g.METRIC_KEYS])
