import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.spatial import cKDTree

def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    z,_,h,w=stack.shape
    baseline=gaussian_filter(stack,(0,0,5,5))
    data=np.einsum('ij,zrjhw->zrihw',np.linalg.inv(mixing),(stack-baseline).reshape(z,7,3,h,w))
    data=data.reshape(stack.shape)/gains[None,:,None,None]
    peaks=[]
    for b in range(21):
        vol=data[:,b]
        im=gaussian_filter(vol,(.25,.68,.68))
        for k,y,x in np.argwhere((im==maximum_filter(im,(3,3,3)))&(im>18)):
            if min(y,x,h-1-y,w-1-x)<3:continue
            patch=vol[:,y-2:y+3,x-2:x+3]
            grid=np.indices(patch.shape).reshape(3,-1).T
            center=np.array([k,2.,2.])
            values=patch.ravel()
            for _ in range(4):
                diff=(grid-center)/psf
                g=np.exp(-.5*(diff**2).sum(1))
                basis=np.column_stack((g,g[:,None]*diff,np.ones(len(g))))
                beta=np.linalg.lstsq(basis,values,rcond=None)[0]
                center+=np.clip(psf*beta[1:4]/max(20,beta[0]),-.38,.38)
                center[0]=center[0].clip(0,z-1)
            if beta[0]>26 and np.linalg.norm(center-[k,2,2])<1.1:
                peaks.append([* (center+[0,y-2,x-2]),b,beta[0]])
    peaks=np.array(peaks)
    tree=cKDTree(peaks[:,:3]*[2,1,1])
    proposals=[]
    for i,group in enumerate(tree.query_ball_tree(tree,.75)):
        if len(group)<3:continue
        trace=np.zeros(21)
        np.maximum.at(trace,peaks[group,3].astype(int),peaks[group,4])
        cand=np.where(codes@(trace>0)>=3)[0]
        for j in cand:
            ix=np.array([v for v in group if codes[j,int(peaks[v,3])] and peaks[v,4]==trace[int(peaks[v,3])]])
            amp=peaks[ix,4]
            cv=amp.std()/amp.mean()
            if cv>.32:continue
            point=np.average(peaks[ix,:3],axis=0,weights=amp).clip(0,np.array(mask.shape)-1)
            if mask[tuple(np.floor(point+.5).astype(int))]:
                proposals.append((len(ix)-cv,j,ix,point,amp.mean()))
    used=set()
    rows=[]
    for _,j,ix,pos,amp in sorted(proposals,key=lambda p:-p[0]):
        if j<n_active and not used.intersection(ix):
            rows.append(np.r_[pos,amp*codes[j]])
            used.update(ix)
    return np.array(rows)
