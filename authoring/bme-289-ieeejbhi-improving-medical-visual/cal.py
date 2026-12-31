import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import linear_sum_assignment

def basis(f):
    x,y=f[:,:2].T
    u=(x-17-29*(x>31.5))/7
    v=(y-31.5)/21
    return np.stack([1+0*u,u,v,u*v,v*v,u*u],1)

def predict(r,model):
    f=r.reshape(-1,6).astype(float)
    out=f.copy()
    for side,(mat,scale,gain) in enumerate(model):
        i=(f[:,0]>31.5)==side
        b=basis(f[i])
        out[i,:2]+=b@mat
        out[i,2:4]*=scale
        out[i,5]*=b[:,:3]@gain
    return out.reshape(r.shape)

def calibrate(cal,r):
    # Obtain a coarse correspondence set from the paired archive.
    smooth=gaussian_filter(cal,(0,.85,.85))
    peaks=(smooth==maximum_filter(smooth,(1,5,5)))&(smooth>.021)
    candidates=[]
    for img,p in zip(smooth,peaks):
        y,x=np.where(p)
        candidates.append(np.stack([x,y,img[y,x]],-1))
    model=[(np.zeros((6,2)),1,np.array([1.,0,0]))]*2
    for it in range(5):
        guess=predict(r,model)
        coords=guess.copy()
        for row,pr,c in zip(coords,guess,candidates):
            d=((pr[:,None,:2]-c[:,:2])**2).sum(2)
            ii,jj=linear_sum_assignment(d+12*(pr[:,None,5]/c[:,2]-1.3)**2)
            row[:,:2]=np.nan
            row[ii,:2]=c[jj,:2]
        f=r.reshape(-1,6)
        loc=coords.reshape(-1,6)[:,:2]
        if it>=2:
            loc=predict(r,model).reshape(-1,6)[:,:2]
            # Fractional centres and local ellipse energy, ignoring adjacent peaks.
            y,x=np.mgrid[-7:8,-7:8]
            x=np.clip(np.rint(loc[:,0,None,None]).astype(int)+x,0,63)
            y=np.clip(np.rint(loc[:,1,None,None]).astype(int)+y,0,63)
            val=cal[np.arange(len(f))[:,None,None]//4,y,x]
            c,s=np.cos(f[:,4,None,None]),np.sin(f[:,4,None,None])
            for _ in range(4):
                dx,dy=x-loc[:,0,None,None],y-loc[:,1,None,None]
                rad=((dx*c+dy*s)/f[:,2,None,None])**2+((dy*c-dx*s)/f[:,3,None,None])**2
                k=np.exp(-.5*rad)
                weight=k*val
                total=weight.sum((1,2)).clip(.02)
                loc+=np.stack([(weight*dx).sum((1,2)),(weight*dy).sum((1,2))],1)/total[:,None]*1.65
            m=(rad*weight).sum((1,2))/total
            scale=np.sqrt((m/(2-m).clip(.1)).clip(.4,2))
            amp=total/(np.pi*f[:,2]*f[:,3]*m.clip(.4))/f[:,5]
        models=[]
        for side in (0,1):
            mask=((f[:,0]>31.5)==side)&np.isfinite(loc[:,0])
            b=basis(f[mask])
            delta=loc[mask]-f[mask,:2]
            ww=np.ones(len(b))
            for _ in range(6):
                mat=np.linalg.lstsq(b*ww[:,None],delta*ww[:,None],rcond=None)[0]
                ww=1/np.sqrt(1+np.sum((b@mat-delta)**2,1)/.6)
            if it>=2:
                ok=mask&(np.linalg.norm(loc-f[:,:2]-basis(f)@mat,axis=1)<1.6)
                z=np.median(scale[ok])
                ok&=(abs(scale-z)<.14)
                gain=np.linalg.lstsq(basis(f[ok])[:,:3],amp[ok],rcond=None)[0]
            else:
                z,gain=1.,np.array([1,0,0])
            models.append((mat,z,gain))
        model=models
    return model

def synthesize(f):
    y,x=np.mgrid[:64,:64].astype('f')
    u,v,w,h,t,a=np.moveaxis(f.astype('f'),-1,0)[...,None,None]
    c,s=np.cos(t),np.sin(t)
    return a*np.exp(-.5*(((x-u)*c+(y-v)*s)**2/w**2+((y-v)*c-(x-u)*s)**2/h**2))

def forecast(cal,r,q):
    return synthesize(predict(q,calibrate(cal,r))).sum(1)
