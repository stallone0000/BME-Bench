import numpy as np
from numpy.linalg import norm, det
from scipy.spatial.transform import Rotation

H,W=132,180
def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def center(x):
    return x-x.mean(0)

from numba import njit

@njit
def render(p,F,K):
    z=np.full(H*W,np.inf)
    i=np.full(H*W,-1)
    w=np.zeros((H*W,3))
    x=K[0,0]*p[:,0]/p[:,2]+K[0,2]
    y=K[1,1]*p[:,1]/p[:,2]+K[1,2]
    for j in range(len(F)):
        a,b,c=F[j]
        bx,by=x[b]-x[a],y[b]-y[a]
        cx,cy=x[c]-x[a],y[c]-y[a]
        den=bx*cy-by*cx
        if den==0:
            continue
        for row in range(int(max(0,np.ceil(min(y[a],y[b],y[c])-1e-7))),int(min(H-1,np.floor(max(y[a],y[b],y[c])+1e-7)))+1):
            for col in range(int(max(0,np.ceil(min(x[a],x[b],x[c])-1e-7))),int(min(W-1,np.floor(max(x[a],x[b],x[c])+1e-7)))+1):
                dx,dy=col-x[a],row-y[a]
                r=(dx*cy-dy*cx)/den
                s=(dy*bx-dx*by)/den
                t=1-r-s
                if min(t,r,s)<-1e-10:
                    continue
                h=row*W+col
                q0,q1,q2=t/p[a,2],r/p[b,2],s/p[c,2]
                depth=1/(q0+q1+q2)
                if 0<depth<z[h]:
                    z[h]=depth
                    i[h]=j
                    w[h,0],w[h,1],w[h,2]=depth*q0,depth*q1,depth*q2
    return z,i,w

def interp(x,f,w):
    return np.einsum('ij,ij...->i...',w,x[f])

def edges(F):
    return np.unique(np.sort(np.concatenate([F[:,[j,j-1]] for j in range(3)]),1),axis=0)

def lengths(x,e):
    return norm(x[e[:,0]]-x[e[:,1]],axis=1)

def normals(x,f):
    a,b,c=x[f].transpose(1,0,2)
    return np.cross(b-a,c-a)

def barriers(raw,p,r,x,prev):
    V,F=raw['V'],raw['F']
    e=edges(F)
    require(p[:,2].min()>=105,'near plane')
    ratio=lengths(p,e)/lengths(V,e)
    require(ratio.min()>=.52 and ratio.max()<=1.64,'edge')
    n,m=normals(p,F),normals(V,F)@r.T
    require(np.all((n*m).sum(1)/(norm(n,axis=1)*norm(m,axis=1))>=.59),'normal')
    base=det(center(V)[F])
    require(np.all(base!=0),'zero reference volume')
    def volume(t):
        v=t/base
        require(v.min()>=.32 and v.max()<=2.1,'signed volume')
    volume(det(center(p)[F]))
    if prev is not None:
        old,new=center(prev)[F],center(x)[F]
        for a,b in [(old,new),(new,old)]:
            volume(det(a))
            mix=[]
            for j in range(3):
                h=a.copy()
                h[:,j]=b[:,j]
                mix.append(det(h))
            volume(sum(mix)/3)
    z,i,w=render(p,F,raw['K'])
    require(np.any(i>=0),'empty render')
    return F[i[i>=0]],w[i>=0]

def rms(d):
    return np.sqrt(np.mean(np.sum(d*d,axis=-1)))

def errors(raw,truth,initial,p,x,s,A):
    star,obj,scale,f,w=truth
    V=raw['V']
    delta=p-star
    e=edges(raw['F'])
    a=center(x)-center(obj)
    return np.array([rms(initial-star),np.percentile(norm(delta,axis=1),95),
                     rms(delta[raw['material'][:,0]<-.5]),
                     rms(interp(p-s/scale*star,f,w)),
                     100*np.mean(((lengths(p,e)-lengths(star,e))/lengths(V,e))**2)**.5,
                     rms(a-A)]),a
