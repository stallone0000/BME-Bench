from verify import *
from inverse import infer
for i,snr,cue,scatter in [(1,9.2,.72,.26),(3,10.65,.36,.28),(4,4.95,.72,.25),(7,6.8,.5,.20),(8,5.0,.25,.55),(11,14.6,.72,.36)]:
    sp=dict(REGIME_SPECS[i],snr=snr,cue=cue,scatter=scatter)
    p,e,z=generate_regime_from_spec(sp,N=640)
    for packet in (prefix(p),p):
        now=time.time()
        prob,m=infer(packet)
        R=packet['seen']
        pr=prob[:,:R]
        rmse=np.mean(((prob[:,0,None]@m)[:,0]-e)**2)**.5
        br=np.mean(np.sum((pr-np.eye(6)[z[:,:R]])**2,-1))
        ll=-np.log(pr[np.arange(len(e))[:,None],np.arange(R),z[:,:R]]).mean()
        print(i,R,'%.4f %.4f %.4f %.2fs %.0fMiB'%(rmse,br,ll,time.time()-now,get_peak_rss_mib()),flush=True)
