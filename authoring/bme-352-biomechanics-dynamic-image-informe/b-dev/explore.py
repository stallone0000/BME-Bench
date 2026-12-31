import sys,time; sys.path.insert(0,'/tests')
import numpy as np, cohort as C
for r in range(12):
    t=time.time()
    s,tr=C.make_regime(r)
    f=C.fields_of(s['mean'],s['modes'],tr['z'])
    a=C.run_branch(s['initial'],s['times'],f,False); b=C.run_branch(s['initial'],s['times'],f,True)
    dd=np.sqrt(((a[1][:,5]-b[1][:,5])**2).mean((1,2))); df=np.sqrt(((a[0][:,5]-b[0][:,5])**2).mean(1)); dP=np.sqrt(((a[2]-b[2])**2).mean((1,2)))
    J=C.nodal_detJ(tr['disp_path'])
    rmsd=np.sqrt((tr['disp']**2).mean((1,2)))
    print(f"{C.REGIMES[r]['name']:28s} B={len(tr['z'])} t={time.time()-t:.1f}s J[{J.min():.2f},{J.max():.2f}] rmsdisp={rmsd.mean():.3f} branchdiff disp={dd.mean():.4f}({dd.min():.4f}) frac={df.mean():.4f} P={dP.mean():.4f} fracsz={(tr['frac']>.25).sum(1).mean():.1f} nan={np.isnan(s['data']).mean():.3f}")
