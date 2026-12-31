import sys
sys.path.insert(0,'/tests')
import numpy as np
from score import metrics
from phantom import generate,M
from instrument import volumes
d,(a,b,v) = generate(509,3,1)
mask = d['mask']
# Explicitly compare a direct padded sliding window implementation in chunks.
q = b*.86
p = a*.92
w = v*.86
result = metrics((a,b,v),(p,q,w),mask)
total = 0.
count = 0
for x,y in zip(v,w):
    def windows(x):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x,1),(3,3,3))[mask].reshape(-1,27)
    X,Y=windows(x),windows(y)
    m,n=X.mean(1),Y.mean(1)
    cov=((X-m[:,None])*(Y-n[:,None])).mean(1)
    sim=(2*m*n+.01)*(2*cov+.03)/((m*m+n*n+.01)*(X.var(1)+Y.var(1)+.03))
    total+=(1-sim).sum()
    count+=len(sim)
np.testing.assert_allclose(result[:3],[.08,.14,total/count],rtol=1e-12)
np.testing.assert_allclose(result[3],np.mean((.14*b[abs(b)>=.5])**2)**.5)
np.testing.assert_allclose(result[4],np.mean((.86*b[abs(b)<=.04])**2)**.5)
print('Direct errors and explicit padded window SSIM agree',result)
