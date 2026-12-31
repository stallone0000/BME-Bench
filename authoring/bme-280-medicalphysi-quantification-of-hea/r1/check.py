import generator as g, helpers as h, numpy as np, time
from ref_metrics import features
from pipeline import features as public
from scipy.ndimage import gaussian_filter
times=[]
for l,s in enumerate(g.REGIME_SPECS):
    err=[]
    for trial in range(3):
        c,Y = g.generate_course(s,15,4523+trial+l*941)
        r=[]
        for k,y in enumerate(Y):
            packet = {f:v[k:k+1] if f in ('fx','hu','sigma','bone') else v for f,v in c.items()}
            packet['history']=np.array(r).reshape((-1,*y.shape))
            t=time.time()
            axis=h.detector(packet)[0]
            t1=time.time()
            clean=h.correct(packet)
            t2=time.time()
            edge,ok=h.deblend(clean)
            t3=time.time()
            raw,ok=h.register(packet,edge,ok)
            reg=h.regularize(packet,raw,ok)[0]+c['plan']
            r.append(reg)
            t4=time.time()
            ideal=g.translate_and_intersect(y,*c['poses'][k])
            yy=ideal-c['plan']
            e=abs(edge-yy)
            diff=abs(reg-y)
            tilt=abs(axis-c['axes'][k])
            pose=h.pose(packet)[:,:,0]-c['poses'][k]
            err.append([np.linalg.norm(tilt),np.mean(abs(pose[:2])),np.mean(abs(pose[2]))*20,np.nanmedian(e[np.isfinite(clean['hu'][...,0])]),diff.mean(),diff.max(),diff[~ok[0]].mean()])
            times.append(1000*np.diff([t,t1,t2,t3,t4]))
        for x,b in zip(features(r,c),public(r,c)):
            assert np.max(abs(x-b))<1.e-10
    print(s['name'],np.round(np.mean(err,0),4),np.round(np.max(err,0),4))
print('ms',np.median(times,0),np.mean(times,0))
