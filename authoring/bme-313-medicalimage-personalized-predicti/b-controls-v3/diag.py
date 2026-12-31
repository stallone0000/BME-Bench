import sys,time; sys.path.insert(0,'/tests'); sys.path.insert(0,'/workspace')
import numpy as np, hidden_gen as h, grade as g
import scan, glioma, losses
c=h.generate_hidden_cohort()
for i in [0,25,225]:
    s=c[i]
    th,fr,_,cnt,_,mut=g.run_one_subject(scan,glioma,losses,s)
    print(s.subject_id,'true',np.round(s.theta_true,3),'\n      est ',np.round(np.asarray(th),3))
