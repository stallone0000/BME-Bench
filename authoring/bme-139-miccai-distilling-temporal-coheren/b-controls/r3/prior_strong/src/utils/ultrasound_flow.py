import numpy as np, cv2
from scipy.ndimage import map_coordinates,gaussian_filter

def register(images):
    y,x=np.indices(images.shape[1:],dtype=float)
    X,Y=(x-x.mean())/30,(y-y.mean())/30
    F=np.stack([np.ones_like(X),X,Y,X*X,X*Y,Y*Y],-1).reshape(-1,6)
    out=[]
    for a,b in zip(images,images[1:]):
        shift,response=cv2.phaseCorrelate(a.copy(),b.copy(),cv2.createHanningWindow(a.shape[::-1],cv2.CV_32F))
        w=np.zeros((6,2))
        w[0]=np.clip(shift,-8,8)
        for sigma,steps in [(1.6,6),(.68,5),(.32,4)]:
            def clean(im):
                sm=gaussian_filter(im,sigma)
                return (sm-gaussian_filter(sm,5))/(gaussian_filter(im,5)+.08)
            prev,cur=clean(a),clean(b)
            gy,gx=np.gradient(prev)
            for _ in range(steps):
                u,v=(F@w).T.reshape(2,*x.shape)
                xx,yy=x-u,y-v
                def warp(arr):
                    return map_coordinates(arr,[yy,xx],order=1,mode='nearest')
                err=(warp(prev)-cur).ravel()
                J=np.concatenate([F*warp(g).reshape(-1,1) for g in (gx,gy)],1)
                valid=((xx>1)&(yy>1)&(xx<x.max()-1)&(yy<y.max()-1)).ravel()
                weight=valid/(1+(err/.09)**2)
                jt=J.T*weight
                delta=np.linalg.solve(jt@J+.025*np.eye(12),jt@err)
                w+=.82*delta.reshape(2,6).T
                if np.linalg.norm(delta)<.002: break
        out.append((F@w).T.reshape(2,*x.shape))
    return np.asarray(out,dtype='f')
