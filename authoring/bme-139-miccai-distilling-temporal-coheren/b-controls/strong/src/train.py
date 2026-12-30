import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.special import expit

def repair(images,teacher,restored,features,flow):
    t,y,x=np.indices(images.shape)
    z=.5*(teacher+restored)
    # Fit shared scanner bias to capsule ridges along outward normals.
    gy,gx=np.gradient(gaussian_filter(z,(0,1,1)),axis=(1,2))
    norm=np.maximum(np.hypot(gx,gy),.5)
    sel=np.abs(z)<.55
    sm=gaussian_filter(images,(0,.9,.9))
    offsets=np.linspace(-1.9,1.9,17)
    profiles=np.stack([map_coordinates(sm,[t[sel],(y+(d-z)*gy/norm**2)[sel],
        (x+(d-z)*gx/norm**2)[sel]],order=1,mode='nearest') for d in offsets])
    score=profiles+.026*offsets[:,None]
    weight=np.exp((score-score.max(0))/.075)
    obs=(weight*offsets[:,None]).sum(0)/weight.sum(0)
    A=features.transpose(0,2,3,1)[sel].astype(float)
    w=np.zeros(12)
    for _ in range(5):
        R=A.T/np.sqrt(1+((obs-A@w)/.55)**2)
        w=np.linalg.solve(R@A+3*np.eye(12),R@obs)
    corr=z-np.einsum('tchw,c->thw',features,w)
    def pull(im,f):
        return map_coordinates(im,[y[0]-f[1],x[0]-f[0]],order=1,mode='nearest')
    forward=corr.copy()
    backward=corr.copy()
    for j,f in enumerate(flow):
        forward[j+1]=.35*corr[j+1]+.65*pull(forward[j],f)
    for j in reversed(range(len(flow))):
        inv=-flow[j]
        for _ in range(3): inv=-np.stack([pull(a,inv) for a in flow[j]])
        backward[j]=.35*corr[j]+.65*pull(backward[j+1],inv)
    return expit(.5*(forward+backward)).astype('f')
