import sys
sys.path[:0] = ["/workspace", "/tests"]
from pipeline import Session
from recipes.features import describe
from phantom_sim import generate_wearer_episode
import numpy as np

for reg, seed in [(3,1001),(11,3003)]:
 for w in ([3] if reg==3 else range(4)):
    ep = generate_wearer_episode(reg,w,seed)
    s = Session(ep['mains_hz'],ep['cal_frames'],ep['cal_targets'])
    m = s.pipe.model
    print(reg,w, 'common',m.common,'rough',m.roughness,flush=True)
    for tick,frame in enumerate(ep['live_frames']):
        m.data=[]
        d,p=s.step(frame)
        err = np.max(abs(p-ep['live_targets'][tick]))
        if (err>0.2 and tick%3==0) or (reg==3 and 378<tick<390):
            print(tick,*(round(v,2) for v in [err,m.shift,m.anchor,m.support,m.gain.min(),m.gain.max(),m.confidence]),m.data,flush=True)
