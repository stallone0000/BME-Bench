from hidden_gen import GROUP_SPECS,_sample_subject_from_spec
from grade import compute_metrics
from scan import scan
from glioma import PDE
from losses import Losses,Fit
import numpy as np
orig=Fit.solve
def solve(self,*args):
    global x,noise,cost
    x=orig(self,*args)
    noise=self.noise
    r=self.residual(x,False)
    cost=r@r
    return x
Fit.solve=solve
for seed in [313202709,313202706]:
 rng=np.random.default_rng(seed + 1009 * 5)
 for i in range(24):
    s=_sample_subject_from_spec(rng,4,i,GROUP_SPECS[4])
    d=scan(s.phi,s.P,s.flair,s.core,s.pet,s.valid,s.sigma)
    p=PDE(d)
    th=Losses(d).infer(p)
    ref=s.theta_true
    m=compute_metrics(s,th)
    if m['spread_balance']>.1 or m['infiltration']>.015:
        print(seed,i,round(m['spread_balance'],4),round(m['infiltration'],4),round(noise,5),round(cost),np.round(ref[:2],2),np.round(x,3),flush=True)
