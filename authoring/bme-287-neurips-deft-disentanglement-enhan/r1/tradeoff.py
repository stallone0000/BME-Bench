"""Keep the same decoder and replay changes to the observation grid."""
import sys
sys.path[:0]=['/tests','/workspace']
from model import GaussianBranchDisentangler
from phantom_b import generate_cohort, COHORT_SPECS
from verify_b import METRIC_KEYS, _decode_and_score
import numpy as np
for i in (0,3,6,9):
    data=generate_cohort(COHORT_SPECS[i])
    grid,prior,logp=GaussianBranchDisentangler.prepare(data['query_eeg'],data['query_maps'],data['cal'])
    def score(label,g):
        ok,msg,m=_decode_and_score(g,prior,logp,data['query_C'],data['query_S'])
        assert ok,msg
        print(COHORT_SPECS[i].name,label,*[round(m[k],6) for k in METRIC_KEYS])
    score('full',grid)
    a=grid.copy()
    a[:,:,3:14]=prior[:,None,None]+.80*(grid[:,:,3:14]-prior[:,None,None])
    score('shrink',a)
    a=grid.copy()
    a[:,:,3:14]+=.20*(grid[:,:,2:13]+grid[:,:,4:15]-2*grid[:,:,3:14])
    score('smooth',a)
    a=grid.copy()
    a[:,:,3:14]=prior[:,None,None]+1.12*(grid[:,:,3:14]-prior[:,None,None])
    score('emphasize',a)
