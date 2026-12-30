from acquire import *
from metrics import *
import decode
net=decode.load()
for i,name in [(2,"respiratory"),(11,"mixed")]:
    good=[]
    for seed in range(21000+i*2000,23000+i*2000):
        y,e,r,_=pulse(name,seed)
        p=decode.decode(net,e,r)
        d=np.zeros(5)
        v,q=score(y,e,r,d,p,e,r,d)
        if max(v/[.115,.038,.036 if name!='slow' else .037,1.05,1,.020])<1 and q[0]<2.55 and q[1]<.56 and not q[2]:
            good.append(seed)
            if len(good)==5: break
    print(repr(name),':',good,',',flush=True)
