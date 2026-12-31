import sys,numpy as np, os,time
from phantom import *
exec(open('solution/features.py').read())
exec(open('solution/update.py').read())
t=time.time()
res=[]
for spec, streams in generate_suite(base_seed=int(sys.argv[2]) if len(sys.argv)>2 else 54397832,n_streams=int(sys.argv[1])):
    vals=[]; n=0; gains=[]
    for stream in streams:
        m={}
        for p in stream:
            ev=observations(p['X_cal'],m)
            v=propose(ev,np.zeros((10,3)),None,m).ravel()
            g=p['a']@v
            gains.append(g-1)
            l,b,e=[p[u+'_meas']@v for u in 'LME']
            y=p['p_meas']*g+l+b+e
            def psd(x):
                z=abs(np.fft.rfft(x*np.hanning(300),1800)[40:180])**2
                return z/z.sum()
            vals.append([abs(g-1),sd(l),sd(b),sd(e),abs(psd(y)-psd(p['p_meas'])).sum()/2])
        n+=len(m['bank'])-max(spec['schedule'])-1
    r=np.mean(vals,axis=0)
    print(spec['id'][:3],r.round(5),round(np.mean(gains),5),n,np.max(vals,axis=0).round(3),round(time.time()-t,2),flush=True)
    res.append(r)
print('avg',np.mean(res,axis=0))
