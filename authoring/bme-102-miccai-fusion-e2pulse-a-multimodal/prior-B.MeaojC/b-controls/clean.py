from acquire import *
from metrics import *
import decode
net=decode.load()
allm=[]
for g,name in enumerate(groups):
 m=[]
 for i in range(5):
    _,y,d=acquire(g,i)
    p=decode.decode(net,np.diff(y,prepend=y[0]),smooth(y,2.6,radius=10,mode='nearest'))
    err,lim=measure(y,d,p,d)
    m.append(err);allm.append(err)
 print(name,np.mean(m,0).round(5))
print(np.mean(allm,0))
