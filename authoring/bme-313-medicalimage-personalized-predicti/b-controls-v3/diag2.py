import sys; sys.path.insert(0,'/tests'); sys.path.insert(0,'/workspace')
import numpy as np, hidden_gen as h, scan, glioma, losses
c=h.generate_hidden_cohort()
for i in [0,225]:
    s=c[i]; d=scan.scan(s.phi,s.P,s.flair,s.core,s.pet,s.valid,s.sigma)
    pde=glioma.PDE(d); L=losses.Losses(d)
    t=s.theta_true; L._z0=np.r_[t[:5],0,0,0,0.4,3.0,t[5],t[6]]
    print(s.subject_id,'true',np.round(t,3)); L.infer(pde)
