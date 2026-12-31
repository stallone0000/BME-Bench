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
    refined=[]
    for img in output:
        # Smooth flat tissue, keeping the width of interfaces.
        low=blur(img,1.)
        edge=blur((img-low)**2,1.)
        lam=1/(1+(edge/.00009)**2)
        refined.append(img+lam*(low-img))
    return np.array(refined)

def predict(stack,curve=1.,strength=.5,time=.65,steps=4,window=21):
    if strength:
        stack=np.array([clean(x,strength) for x in stack])
    fields=np.array([[flow(a,b,window,steps) for a,b in zip(X,Y)] for X,Y in zip(stack,stack[1:])])
    if time:
        fields=gaussian_filter1d(fields,time,axis=1,mode='wrap')
    boundary=np.min(np.minimum(grid,63-grid),axis=2)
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
            margin=np.minimum(boundary-.5*np.abs(v).max(-1),boundary)
            mix=np.clip((3-margin)/4,0,1)[...,None]
            # Extrapolate motion where one side runs out of the field of view.
            if len(acc)==1:
                weight=np.hypot(*np.gradient(a))+np.hypot(*np.gradient(b))
                weight*=boundary>7
                avg=(weight[...,None]*g).sum((0,1))/(weight.sum()+1e-6)
                sign=1 if j==0 else -1
                v=(1-mix)*v+mix*(v+sign*(acc[0]-avg))
                g=(1-mix)*g+mix*avg
            row=[]
            for u in [.25,.5,.75]:
                left=-u*v+.5*u*(1-u)*g
                right=left+v
                def visibility(d):
                    p=grid+d
                    return np.clip(np.minimum(p,63-p).min(-1)+1,0,1)
                wa=(1-u)*visibility(left)
                wb=u*visibility(right)
                row.append((wa*warp(a,left,cv2.INTER_LANCZOS4)+wb*warp(b,right,cv2.INTER_LANCZOS4))/(wa+wb+1e-8))
            pred.append(row)
        outputs.extend(np.stack(pred,axis=1))
    return np.array(outputs)
