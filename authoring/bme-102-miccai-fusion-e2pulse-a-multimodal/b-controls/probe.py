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
for P in [39.3,48.7,58.4]:
 for w in [3,4,5,6]:
    for s in [0,.35]:
        print(P,w,s,trial(P,w,.35,14,4,s).round(4))
