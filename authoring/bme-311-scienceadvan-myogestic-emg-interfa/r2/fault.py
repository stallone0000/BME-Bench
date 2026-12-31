import sys
sys.path[:0] = ["/workspace", "/tests"]
from pipeline import Session
from recipes.features import describe
from phantom_sim import generate_wearer_episode
import numpy as np

for reg, seed in [(11,1939826768),(11,665212825)]:
 for w in range(4):
    ep = generate_wearer_episode(reg,w,seed)
    s = Session(ep['mains_hz'],ep['cal_frames'],ep['cal_targets'])
    m = s.pipe.model
    print(reg,w, 'common',m.common,'rough',m.roughness,flush=True)
    for tick,frame in enumerate(ep['live_frames']):
        d,p=s.step(frame)
        err = np.max(abs(p-ep['live_targets'][tick]))
        if err>0.18:
            print(tick,np.round(p,2),np.round(ep["live_targets"][tick],2),*(round(v,2) for v in [err,m.shift,m.anchor,m.support,m.gain.min(),m.gain.max(),m.confidence]),flush=True)
