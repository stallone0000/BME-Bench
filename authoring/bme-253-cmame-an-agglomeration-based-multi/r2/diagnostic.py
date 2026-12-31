import numpy as np
from estimate import Burst
from verify import generate_regime,REGIMES
from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1,user_api="blas"):
    inputs,t=generate_regime(REGIMES[1])
    m=Burst(**inputs)
    orig=m.start()
    pred=m.fit()
    e=(pred-t['q_true']).T
    se=np.sqrt(np.mean(e.reshape(-1,1024)**2,1))
    for i in np.argsort(-se)[:6]:
        sl=slice(i*4,i*4+4)
        print(i,se[i], t['failed_shot'][i], t['shadow_shot'][i])
        print(orig[0][i,:,:2].round(1),m.p[i,:,:2].round(1),m.a[sl].round(2),m.c[sl,8:-9].round(2))
        print('lag',m.c[sl,7], 'residual', np.mean(np.minimum(m.e[sl]**2,.06**2)*m.good[sl],1)**.5)
        for shot in range(4):
            tr=t['q_true'][:,4*i+shot].reshape(16,16)
            from scipy.ndimage import maximum_filter
            print('peaks', np.array(np.where((maximum_filter(tr,size=3)==tr)&(tr>.05)))[::-1].T.ravel())
