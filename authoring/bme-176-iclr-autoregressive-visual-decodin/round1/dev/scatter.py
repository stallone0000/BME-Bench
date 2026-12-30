from verify import *
from inverse import infer
for snr, cue, scatter in [(4.98,.20,.515),(5.05,.19,.50),(5.,.225,.515)]:
    for offsets in [(932030,53711271),(38124079,67634329)]:
        sp=dict(REGIME_SPECS[4],snr=snr,cue=cue,scatter=scatter)
        stats=[]
        for seed in offsets:
            p,e,z=draw_cohort(sp,640,seed)
            avg=[]
            for packet in (prefix(p),p):
                prob,m=infer(packet)
                R=packet['seen']
                pr=prob[:,:R]
                rmse=np.mean(((prob[:,0,None]@m)[:,0]-e)**2)
                br=np.mean(np.sum((pr-np.eye(6)[z[:,:R]])**2,-1))
                ll=-np.log(pr[np.arange(len(e))[:,None],np.arange(R),z[:,:R]]).mean()
                avg.append([rmse,br,ll])
            stats.append(avg)
        m=np.mean(stats,axis=0)
        print(snr,cue,scatter,offsets,np.sqrt(m[:,0]),m[:,1].mean()**.5,m[:,2].mean(),flush=True)
