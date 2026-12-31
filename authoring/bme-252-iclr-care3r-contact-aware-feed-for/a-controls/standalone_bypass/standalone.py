import numpy as np

def reconstruct(c):
    estimates = []
    y,x=np.indices((80,96))
    for t,a,m,z in zip(c['tip'],c['shaft'],c['mask'],c['depth']):
        u,v = (x-t[0])/16,(y-t[1])/16
        k = (m==0)&(z>0)&(u*u+v*v<1.)
        terrain=np.linalg.lstsq(np.stack([u[k]*0+1,u[k],v[k]],1),z[k],rcond=None)[0]
        s = ((x-t[0])*(a[0]-t[0])+(y-t[1])*(a[1]-t[1]))/np.sum((a-t)**2)
        k = (m==1)&(z>0)
        curve=np.polyfit(s[k],z[k],2)
        estimates.append(np.r_[terrain,0,0,0,np.polyval(curve,[0,.08,.2,.4,.7,1])])
    return np.array(estimates)
