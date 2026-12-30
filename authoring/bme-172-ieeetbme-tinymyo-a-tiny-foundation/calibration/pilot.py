import sys,time
sys.path[:0]=['/workspace','/tests']
from phantom import *
from score import metrics
from proto import recover
from device import load_device
from receiver import Receiver
net=load_device(Receiver)
g=np.random.default_rng(int(sys.argv[1]))
start=time.monotonic()
data=[]
for regime in REGIMES:
    group=[]
    for i in range(8):
        c,src=window(net,regime,g)
        y=recover(net,c,'cont',180)
        group.append(metrics(net,c,y,src))
    print(regime,np.mean(group,0).round(6),np.max(group,0).round(4),round(time.monotonic()-start,2),flush=True)
    data.append(np.mean(group,0))
print('mean',np.mean(data,0),'max',np.max(data,0),flush=True)
