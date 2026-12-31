import sys, numpy as np
sys.path[:0]=['/frozen','/solution']
import generator as G, estimator as E
for k in [9,10,11,8,0,1,2,3,4,5,6,7]:
    d=G.generate_cohort(*G.COHORT_SPECS[k])
    z,v=E.estimate(d.eeg,d.maps)
    ez,ev=E.estimate(d.cal_eeg,d.cal_maps)
    np.savez('/results/fit/%d.npz'%k,z=z,v=v,ez=ez,ev=ev,C=d.C,S=d.S,c=d.cal_C,s=d.cal_S)
    print(k,flush=True)
    del d
