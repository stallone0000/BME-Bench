import sys
sys.path[:0]=['/workspace','/tests']
import generator as g
g.MASTER_SEED=816490721
import inference as i
import numpy as np
np.set_printoptions(precision=3, suppress=True)
c,t,_=g.generate_study(3,0)
f=[9,12,15]
print('truth',t['shift'][f].ravel())
orig=i.harmonic
def log(a,v,w,tol):
    r=orig(a,v,w,tol)
    if tol==.19:
        print(v[f].ravel(),r[f].ravel())
    return r
i.harmonic=log
s=i.predict_sequence(c)[2]
print('final',s[f].ravel())
