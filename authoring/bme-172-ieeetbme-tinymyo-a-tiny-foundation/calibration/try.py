import sys,time
sys.path[:0]=['/workspace','/tests']
from phantom import *
from score import metrics
from proto import recover
from device import load_device
from receiver import Receiver
net=load_device(Receiver)
for mode in sys.argv[1:]:
    g=np.random.default_rng(1627)
    start=time.monotonic()
    data=[]
    for regime in REGIMES:
        c,src=window(net,regime,g)
        y=recover(net,c,*mode.split(':')[:1],its=int(mode.split(':')[-1]) if ':' in mode else 65)
        m=metrics(net,c,y,src)
        print(mode,regime,m.round(4),round(time.monotonic()-start,2),flush=True)
        data.append(m)
    print('mean',np.mean(data,0),flush=True)
