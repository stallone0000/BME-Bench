from dataset_gen import generate_cohort
from scan import scan
from glioma import PDE
from losses import Losses,Fit
import numpy as np
orig=Fit.solve
def solve(self,*args):
    global x,noise
    x=orig(self,*args)
    noise=self.noise
    return x
Fit.solve=solve
for seed,groups in [(3938598691,[4,11]),(4294762560,[5])]:
    cohort,_=generate_cohort(seed=seed)
    for subject in cohort:
        if subject['group_id'] not in groups: continue
        d=scan(**subject['obs'])
        p=PDE(d)
        th=Losses(d).infer(p)
        ref=subject['truth']['theta']
        est=p.forecast(th)[2]*d.phi>.01
        goal=subject['truth']['w12']>.01
        sb=np.log(th[0]*ref[1]/(th[1]*ref[0]))
        inf=np.sum(est^goal)/(est.sum()+goal.sum())
        if abs(sb)>.09 or inf>.015:
            print(subject['subject_id'],round(sb,4),round(inf,4),round(noise,5),np.round(ref[:2],2),np.round(x,3),flush=True)
