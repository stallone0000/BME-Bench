import numpy as np

def dot(a,b):
    return np.sum(a*b,axis=-1)

def geometry(x,f):
    a,b,c=x[:,f].transpose(3,0,1,2,4)
    return np.cross(b-a,c-a),dot(a,np.cross(b,c)).sum(-1)/6000.

def metrics(f,b,d,bp,dp):
    x,xp=b+d,bp+dp
    nb,_=geometry(bp,f)
    _,v=geometry(x,f)
    nx,vp=geometry(xp,f)
    def rms(r):
        return np.sqrt(dot(r,r).mean())
    err=xp-x
    mag=dot(d,d)
    scores=[rms(err),rms((dp-d)[mag>=4]),rms((dp-d)[mag<=.16]),
            rms(np.roll(err,-1,axis=0)-err),np.abs(v-vp).mean()]
    h=xp[:,130:]-xp[:,:130]
    hb=bp[:,130:]-bp[:,:130]
    bounds=[(dot(nx,nb)/dot(nb,nb)).min(),(dot(h,hb)/np.sqrt(dot(hb,hb))).min(),vp[:,0].min(),(vp[:,1]-vp[:,0]).min()]
    return np.array(scores),np.array(bounds)
