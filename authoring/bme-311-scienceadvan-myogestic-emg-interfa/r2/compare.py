import sys
sys.path[:0]=['/workspace','/tests']
from pipeline import Session
from run_verifier import _empty_acc,_accumulate_wearer_metrics,_finalize_metrics
from phantom_sim import generate_wearer_episode
import numpy as np
for seed,idx in [(1939826768,11),(665212825,11),(20261231,11),(3003,8),(1001,11),(2002,11),(20261231,10)]:
    acc=_empty_acc()
    for w in range(4):
        ep=generate_wearer_episode(idx,w,seed)
        s=Session(ep["mains_hz"],ep["cal_frames"],ep["cal_targets"])
        poses=np.array([s.step(f)[1] for f in ep['live_frames']])
        _accumulate_wearer_metrics(acc,poses,ep['live_targets'])
    print(seed,idx+1,*(round(v,6) for v in _finalize_metrics(acc).values()),flush=True)
