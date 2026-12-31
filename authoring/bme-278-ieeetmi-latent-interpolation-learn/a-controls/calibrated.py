import torch
import numpy as np
import cv2


def condition(a,b,level):
    t,_,s,h,w = a.shape
    grid = np.indices((h,w),dtype='f')[::-1].transpose(1,2,0)
    def flow(x,y):
        return cv2.calcOpticalFlowFarneback(x*255,y*255,None,.5,4,21,6,7,1.5,
                                             0)
    def remap(img,xy):
        return cv2.remap(img,xy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    def halfway(x,y):
        f = flow(x,y)
        g = flow(y,x)
        def advect(img,u,r):
            xy = grid-u*.5
            for _ in range(3):
                xy = grid-remap(u,xy)*.5
            err = np.linalg.norm(u+remap(r,grid+u),axis=2)
            conf = remap(np.exp(-.25*err**2),xy).clip(.1,1)
            return remap(img,xy),conf
        p,w1 = advect(x,f,g)
        q,w2 = advect(y,g,f)
        mid = (w1*p+w2*q)/(w1+w2)
        return [.75*p+.25*mid,.75*q+.25*mid]
    pair = np.stack([halfway(x,y) for x,y in zip(a.reshape(-1,h,w).numpy(),
                                                b.reshape(-1,h,w).numpy())])
    raw = np.stack([a.reshape(-1,h,w).numpy(),b.reshape(-1,h,w).numpy()],1)
    pair = .60*raw+.40*pair
    pair -= .043*np.exp(-((pair-.37)/.128)**2)
    return torch.from_numpy(pair).float().clamp(0,1), torch.zeros(t*s,3,h//2,w//2)
