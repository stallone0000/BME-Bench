"""Supplemental analytic slab tests outside the calibrated accuracy suites."""
import hashlib
import numpy as np
from scipy.special import ndtr
from cine import reconstruct
from judge import geometry,drift

for t,h,w,s,dt,leak in [(10,64,64,1.2,.04,0.),(16,192,192,2.,.11,.25),
                         (13,64,192,1.6,.073,.22),(11,192,64,1.4,.061,.18)]:
    y,x=np.indices((h,w))
    img=np.empty((3,t,h,w))
    lab=np.zeros_like(img,np.uint8)
    prob=np.full((3,t,2,h,w),.01,'f')
    angle=np.arange(t)*2*np.pi/t
    depth=8+np.cos(angle)
    mix=np.repeat((np.eye(3)-leak*np.array([[1,-1,0],[-1,2,-1],[0,-1,1]]))[None],t,axis=0)
    centers=[]
    for z in range(3):
        for j,q in enumerate(angle):
            cy=h//2+2*np.sin(q)+z
            cx=w//2+2*np.cos(q)-z
            centers.append([cy,cx])
            r=np.hypot(y-cy,x-cx)
            a=12+z+2*np.cos(q)
            b=np.sqrt(a*a+1400/depth[j])
            image=60+94*ndtr(a-r)+63*ndtr(r-b)
            im=lab[z,j]
            im[r<b+1]=2
            im[r<a-1]=1
            for k in (1,2): prob[z,j,k-1][im==k]=(.983,.963)[k-1]
            if max(w,h)>128:
                for d in range((j+z)%3):
                    offset=55*(-1)**d
                    rr=np.hypot(y-cy-offset*(h==192),x-cx-offset*(h!=192))
                    image=np.where(rr<26,60+80*ndtr(a-rr)+63*ndtr(rr-b),image)
                    im[rr<b]=2
                    im[rr<a]=1
                    for k in (1,2): prob[z,j,k-1][(im==k)&(rr<b)]=.91
            img[z,j]=image
    inputs=(np.rint(np.einsum('tij,jthw->ithw',mix,img)).astype('u1').reshape(-1,h,w),
            lab.reshape(-1,h,w),prob.reshape(-1,2,h,w),s,dt,mix,depth)
    arrays=[x for x in inputs if isinstance(x,np.ndarray)]
    def checksum(): return hashlib.sha256(b''.join(x.tobytes() for x in arrays)).digest()
    for x in arrays: x.flags.writeable=False
    original=checksum()
    c,p=reconstruct(*inputs)
    assert checksum()==original
    assert np.linalg.norm(c-centers,axis=1).max()<1 and geometry(p,c,(h,w))
    assert drift(p,s,depth)<=.001
    print('PASS',t,h,w,s,dt,leak,'drift',drift(p,s,depth))
