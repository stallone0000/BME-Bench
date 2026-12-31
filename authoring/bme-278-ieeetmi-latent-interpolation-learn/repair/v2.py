import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

cv2.setNumThreads(1)
grid = np.indices((64,64),dtype='f')[::-1].transpose(1,2,0)

def warp(src,offset,mode=cv2.INTER_CUBIC):
    return cv2.remap(src,grid+offset,None,mode,borderMode=cv2.BORDER_REFLECT)

def blur(x,s):
    return cv2.GaussianBlur(x,(0,0),s)

def flow(a,b,window=13,steps=3):
    def fb(x,y):
        return cv2.calcOpticalFlowFarneback(x*255,y*255,None,.5,3,window,5,5,1.1,0)
    f=fb(a,b)
    x,y=np.gradient(a)
    shift=np.average(f.reshape(-1,2),axis=0,weights=(x*x+y*y+1e-9).ravel())
    u=fb(a,warp(b,shift))+shift
    v=fb(b,warp(a,-shift))-shift
    w=(u-v)*.5
    for _ in range(2):
        w=(warp(u,-w*.5)-warp(v,w*.5))*.5
    for k in range(steps):
        p,q=warp(a,-.5*w),warp(b,.5*w)
        m=(p+q)*.5
        gx=cv2.Sobel(m,-1,1,0,scale=.125)
        gy=cv2.Sobel(m,-1,0,1,scale=.125)
        d=p-q
        xx,xy,yy,dx,dy=blur(np.stack((gx*gx,gx*gy,gy*gy,d*gx,d*gy),-1),max(1.1,2.-.4*k)).transpose(2,0,1)
        xx+=.00022
        yy+=.00022
        delta=np.stack((yy*dx-xy*dy,xx*dy-xy*dx),-1)/(xx*yy-xy**2)[...,None]
        w=blur(w+.75*delta,.68)
    return w

def clean(stack,strength=1.):
    # Denoise by estimating a temporal subspace for each overlapping patch
    padded=np.pad(stack,((0,0),(4,4),(4,4)),mode='reflect')
    blocks=np.lib.stride_tricks.sliding_window_view(padded,(8,8),axis=(1,2))
    X=blocks[:,::4,::4].transpose(1,2,0,3,4).copy().reshape(-1,8,64)
    mu=X.mean(1,keepdims=True)
    Y=X-mu
    vals,U=np.linalg.eigh(Y@Y.transpose(0,2,1))
    noise=np.median(vals[:,4])
    gain=np.clip(1-strength*(noise*4+.003)/(vals.clip(0)+1e-8),0,1)
    out=(mu+(U*gain[:,None])@(U.transpose(0,2,1)@Y)).reshape(17,17,8,8,8).transpose(2,0,1,3,4)
    acc=np.zeros_like(padded)
    for i in range(8):
        for j in range(8):
            acc[:,i:i+65:4,j:j+65:4]+=out[...,i,j]
    output=acc[:,4:-4,4:-4]*.25
    return output

def predict(stack,curve=1.,strength=.5,time=.65,steps=4,window=15):
    if strength:
        stack=np.array([clean(x,strength) for x in stack])
    fields=np.array([[flow(a,b,window,steps) for a,b in zip(X,Y)] for X,Y in zip(stack,stack[1:])])
    if time:
        fields=gaussian_filter1d(fields,time,axis=1,mode='wrap')
    outputs=[]
    for j in range(4):
        pred=[]
        for t,v in enumerate(fields[j]):
            acc=[]
            for k in [-1,1]:
                if 0<=j+k<4:
                    n=fields[j+k,t]
                    side=warp(n,k*v)
                    acc.append(k*(warp(n,k*.5*(v+side))-v))
            g=blur(np.mean(acc,axis=0),2)*curve
            a,b=stack[j:j+2,t]
            pred.append([(1-u)*warp(a,-u*v+.5*u*(1-u)*g,cv2.INTER_LANCZOS4)+
                           u*warp(b,(1-u)*v+.5*u*(1-u)*g,cv2.INTER_LANCZOS4)
                           for u in [.25,.5,.75]])
        outputs.extend(np.stack(pred,axis=1))
    return np.array(outputs)
