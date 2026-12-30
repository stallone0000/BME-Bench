import sys
sys.path[:0] = ['/solution','/workspace','/tests']
import numpy as np
import sensor, captures, model
from collections import Counter
counts = Counter()
def tick(module,args,result):
    counts[type(module).__name__]+=1
handle = sensor.nn.modules.module.register_module_forward_hook(tick)
video,imu,fs,ref,rate = captures.capture('crossing',0)
dc,delta,s,q = sensor.acquire(video,imu)
handle.remove()
print(counts)
print('support',float(s.min()),float(s.max()),'quality',float(q.min()),float(q.max()))
print('rms(delta)',np.mean(delta**2)**.5)
def run(s,q):
    output = model.forward(dc,delta,s,q,imu,fs)
    return sensor.integrate(output,fs)
wave=run(s,q)
print('relative rms if gain calibration ignored',np.linalg.norm(wave-run(np.ones_like(s),np.ones_like(q)))/np.linalg.norm(wave))
