from verify import *
from inverse import infer
for i in [0,1,3,5,6,8,11]:
    sp=REGIME_SPECS[i].copy()
    sp['snr'] *= 1.15
    p,e,z=generate_regime_from_spec(sp,N=256)
    for packet in (prefix(p),p):
        now=time.time()
        prob,m=infer(packet)
        R=packet['seen']
        pr=prob[:,:R]
        rmse=np.mean(((prob[:,0,None]@m)[:,0]-e)**2)**.5
        br=np.mean(np.sum((pr-np.eye(6)[z[:,:R]])**2,-1))
        ll=-np.log(pr[np.arange(len(e))[:,None],np.arange(R),z[:,:R]]).mean()
        print(i,R,'%.4f %.4f %.4f %.2fs %.0fMiB'%(rmse,br,ll,time.time()-now,get_peak_rss_mib()),flush=True)
