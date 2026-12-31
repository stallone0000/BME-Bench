import sys
sys.path[:0] = ["/workspace", "/tests"]
from pipeline import Session
from recipes.features import describe
from phantom_sim import generate_wearer_episode
import numpy as np

for reg, seed in [(10,20261231),(3,2002),(11,2002)]:
 for w in range(4):
    ep = generate_wearer_episode(reg,w,seed)
    s = Session(ep['mains_hz'],ep['cal_frames'],ep['cal_targets'])
    m = s.pipe.model
    print(reg,w, 'common',m.common,'rough',m.roughness,flush=True)
    for tick,frame in enumerate(ep['live_frames']):
        d,p=s.step(frame)
        err = np.max(abs(p-ep['live_targets'][tick]))
        if (tick%20==0 and abs(m.shift)>.01) or (err>.22 and tick%4==0):
            print(tick,*(round(v,2) for v in [err,m.shift,m.anchor,m.support,m.gain.min(),m.gain.max(),m.confidence]),flush=True)
