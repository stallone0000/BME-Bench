import decode
from acquire import *
from metrics import *
net=decode.load()
for period in [44,48,52,56,60]:
 for width in [5.4,6,6.6]:
    scores=[]; lim=[]
    for i in range(10):
        y,e,u=contact(np.random.default_rng(i),period,width)
        m,l=measure(y,t,decode.decode(net,e,u),t)
        scores.append(m);lim.append(l)
    print(period,width,np.round(np.mean(scores,0),4),np.round(np.max(lim,0),3))
