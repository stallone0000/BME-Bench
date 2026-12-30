import sys
sys.path[:0]=['/tests','/tests/fixed']
from clips import *
from score import *
import bench,torch
torch.set_num_threads(1)
m=bench.instrument()
for k in reversed(range(6,12)):
 for b in range(3):
    best=(100,None)
    P=np.array([target(k,b,n) for n in range(900)])
    with torch.no_grad(): Y=torch.cat([m(torch.tensor(q,dtype=torch.float32))[0] for q in np.array_split(P,18)]).double().numpy()
    Y=(Y-Y.mean(1,keepdims=True))/Y.std(1,keepdims=True)
    for n in np.argsort((Y-P).std(1)+.55*np.diff(Y-P).std(1)/np.diff(P).std(1))[:65]:
        p=target(k,b,n)
        j=bench.read_signal(m,p)[1]
        rng=np.random.default_rng(n)
        vals=[]
        for scale in [0,.012,.025,.035]:
            noise=np.convolve(rng.normal(size=300),[.45,.78,.45],'same')
            y,i=bench.read_signal(m,p+scale*noise)
            a=errors(p,y,m.codebook.weight.numpy().astype(float),i,j,np.zeros(1))
            vals.append(a)
            if a[5]>.4 or a[6]>2 or a[2]>.143 or a[1]>.213 or a[0]>.111:break
        if len(vals)<4:continue
        cost=np.max(np.max(vals,0)/[.105,.201,.121,.156,1,.4,2,1.58,1])+.25*np.mean(vals,0)[2]/.1
        if cost<best[0]:best=(cost,n)
        if cost<=1.26:break
    print(k,b,*best,flush=True)
