from metrics import *
import decode
from scipy.ndimage import gaussian_filter1d
net=decode.load()
def trial(P,w,h,l,b,s=0):
    t=np.arange(960)
    y=np.zeros(960)
    for i in np.arange(-P,1000+P,P)+17.3:
        g=lambda m,v: np.exp(-.5*((t-i-m)/v)**2)
        y+=g(0,w)+h*g(l,b)+s*g(5,9)
    y=(y-y.mean())/y.std()
    e=np.diff(y,prepend=y[0])
    r=gaussian_filter1d(y,2.6,mode='nearest')
    p=decode.decode(net,e,r)
    d=np.zeros(5)
    v,q=score(y,e,r,d,p,e,r,d)
    return np.r_[v,q[:2]]
rng=np.random.default_rng(614)
for P in [36.1,41.1,46.1,52.1,58.1]:
 results=[]
 for i in range(450):
    params=rng.uniform([3.6,.12,11,2.5,-.1],[5.8,.65,18,6,.8])
    v=trial(P,*params)
    results.append((v[2]+v[5]*.32+.002*v[3],params,v))
 for _,params,v in sorted(results)[:4]: print(P,params.round(2),v.round(4),flush=True)
