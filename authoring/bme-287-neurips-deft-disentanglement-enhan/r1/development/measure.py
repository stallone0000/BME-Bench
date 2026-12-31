import sys,time
sys.path[:0]=['/tests','/workspace']
from phantom_b import *
from verify_b import _decode_and_score
from model import GaussianBranchDisentangler as Branch
for idx in map(int,sys.argv[1:]):
    s=COHORT_SPECS[idx]
    batch=generate_cohort(s)
    t=time.monotonic()
    out=Branch.prepare(batch['query_eeg'],batch['query_maps'],batch['cal'])
    dt=time.monotonic()-t
    ok,msg,m=_decode_and_score(*out,batch['query_C'],batch['query_S'])
    print(s.name,round(dt,3),msg,[round(v,5) for v in m.values()],flush=True)
