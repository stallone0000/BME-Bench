from capture import *
from score import *
import decode
net=decode.load()
for i,name in enumerate(REGIMES):
    rows=[]
    for j in range(260):
        seed=62301+i*300+j
        _,truth=record(name,seed)
        y,e,r,d=truth
        p=decode.decode(net,e,r)
        m,h=evaluate(p,(e,r,d),truth)
        if np.all(h<=[2.55,.63,0]):
            rows.append((np.linalg.norm((m/(LIMIT*[1,1,1,1,1,1]))**3),seed,m))
    rows=sorted(rows)[:5]
    print(name,[int(a[1]) for a in rows],np.mean([a[2] for a in rows],axis=0).round(4),flush=True)
