import numpy as np

def geometry():
    t=np.r_[np.arange(6)/6, (np.arange(10)+.25)/10]*2*np.pi
    r=np.repeat([.34,.70],[6,10])
    axes=np.stack([np.cos(t)*r,np.sin(t)*r,np.sqrt(1-r*r)],1)
    grid=np.stack(np.meshgrid(*([np.arange(12)-5.5]*3),indexing='ij'),-1)
    return axes,grid

def volume(u,f,h,b,tilt):
    _,grid=geometry()
    z=np.einsum('xyzi,bi->bxyz',grid,u)
    rho=(grid**2).sum(-1)-z**2
    w=(1.7/f[:,None,None,None]) # f MHz
    ff=np.exp(-.5*(rho/w**2+(z/10)**2))
    depth=z+np.einsum('xyzi,bi->bxyz',grid,tilt)
    ct=b[:,None,None,None]*np.clip(h[:,None,None,None]*.5+.5-abs(depth),0,1)
    strength=b*h
    amp=np.exp(-.28*f*strength)
    target=amp[:,None,None,None]*np.exp(-.5*(rho/(w*1.07)**2+((z+.20*strength[:,None,None,None])/10)**2))
    return (ff,ct,f*1e6,48-44*u,u),target
