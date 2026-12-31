import sys
sys.path[:0] = ["/workspace", "/tests"]
from pipeline import Session
from recipes.features import describe
from phantom_sim import generate_wearer_episode
import numpy as np

# Uncorrelated phases at all integer frequencies, averaged in power.
def passband(lo,hi):
    t = np.arange(360)/2000
    response = []
    for f in range(lo,hi+1):
        w = 2*np.pi*f*t
        window = np.tile([np.sin(w),np.cos(w)], (16,1))
        p = describe(window,np.sqrt(np.mean(window**2,axis=1)).astype(np.float32))
        response.append(p[0] + p[33])
    return np.sqrt(np.mean(response))
a,b = passband(20,180),passband(30,390)
print('RMS ratio 20-180 / 30-390',a/b,'relative attenuation %',100*(1-a/b),flush=True)
for seed,idx in [(s,i) for s in [20261231,2002,20260311,1001,3003] for i in [2,3]]:
    for wearer in range(4):
        ep = generate_wearer_episode(idx, wearer, seed)
        sess = Session(ep["mains_hz"],ep["cal_frames"],ep["cal_targets"])
        model = sess.pipe.model
        distances = []
        shift = []
        errors = []
        for tick,frame in enumerate(ep["live_frames"]):
            before = model.shift
            locked = model.support > 0.35
            drive,pose = sess.step(frame)
            if locked:
                distances.append(abs(before-model.shift))
            shift.append(model.shift)
            errors.append(np.max(abs(pose-ep['live_targets'][tick])))
            assert np.all((model.gain >= 1/1.55) & (model.gain <= 1/0.55))
        print('seed',seed,'regime',idx+1,'wearer',wearer,'peak locked step',max(distances),'peak pose error',max(errors),flush=True)
        if seed==20261231 and wearer==1 and idx==3:
            print('407..419',min(shift[407:420]),max(shift[407:420]),'peak error',max(errors[407:420]),flush=True)
        assert max(distances) <= 0.5+1e-12
