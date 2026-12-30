import sys
sys.path.insert(0,'/workspace')
sys.path.insert(0,'/tests')
import sensor, captures, numpy as np
counts={}
def count(m,args,out):
    key=type(m).__name__
    counts[key]=counts.get(key,0)+1
def hook(m,args,out):
    if isinstance(m,(sensor.ChannelPool,sensor.SpatialAttentionGate,sensor.torch.nn.MultiheadAttention,sensor.torch.nn.Conv2d)):
        count(m,args,out)
sensor.torch.nn.modules.module.register_module_forward_hook(hook)
v,a,fs,p,h=captures.capture(3,1)
dc,w,s,q=sensor.acquire(v,a)
print(counts, 'gain range',s.min(),s.max(),q.min(),q.max())
assert len(counts)==4 and min(counts.values())==1
assert np.allclose(w[:-1]/q[:-1,None,None]/s,np.diff(v.astype('f'),axis=0)/np.diff(v.astype('f'),axis=0).std(),rtol=1e-5)
print('polarity and timing check',captures.errors(sensor.integrate(np.r_[-np.diff(p),0],fs),np.array([h[(i-2)*fs:(i+2)*fs].mean() for i in range(4,58,2)]),a,fs,p,h))
