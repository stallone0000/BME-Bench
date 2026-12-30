import numpy as np
from views import render,norm

limits=np.array([[.63,.11,.085,.0825,.325,.113],
                 [.68,.112,.0865,.0835,.333,.122],
                 [.71,.114,.088,.085,.34,.132]])
names=['initial','material','bed','lift','strain','increment']

def center(p): return p-p.mean(0)
def rms(a): return np.sqrt(np.sum(a*a)/len(a))
def edges(f): return np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
def length(p,E): return norm(p[E[:,0]]-p[E[:,1]],axis=1)
def det(a,b,c): return (a*np.cross(b,c)).sum(1)
def bounds(x,lo,hi):
    if not ((x>=lo)&(x<=hi)).all(): raise ValueError((lo,hi,x.min(),x.max()))

def barrier(f,P,R,X=None,prev=None):
    V,F=f['V'],f['F']
    bounds(P[:,2],105,np.inf)
    E=edges(F)
    bounds(length(P,E)/length(V,E),.52,1.64)
    def normal(Y):
        a,b,c=Y[F].transpose(1,0,2)
        n=np.cross(b-a,c-a)
        return n/norm(n,axis=1)[:,None]
    bounds((normal(P)*(normal(V)@R.T)).sum(1),.59,np.inf)
    def rows(Y): return center(Y)[F].transpose(1,0,2)
    den=det(*rows(V))
    bounds(det(*rows(P))/den,.32,2.1)
    if X is not None:
        a,b,c=rows(prev)
        d,e,g=rows(X)
        bounds(np.array([det(a,b,c),(det(d,b,c)+det(a,e,c)+det(a,b,g))/3,
                         (det(a,e,g)+det(d,b,g)+det(d,e,c))/3,det(d,e,g)])/den,.32,2.1)
    if not (render(P,F,f['K'])[0]>=0).any(): raise ValueError('empty render')

def reference(f,truth,prev):
    X,P,s,R,exposures=truth
    V=f['V']
    u,d,v=np.linalg.svd(V.T@center(X))
    assert np.linalg.det(u@v)>0
    barrier(f,P,R,X,prev)
    for Pt,Rt in exposures: barrier(f,Pt,Rt)
    return rms(center(V)@u@v-center(X))

def scores(f,truth,init,final,X,Aprev):
    Xt,Pt,st,_,_=truth
    s,R,P=final
    V,F=f['V'],f['F']
    diff=P-Pt
    ids,_,W=render(Pt,F,f['K'])
    good=ids>=0
    lift=np.einsum('ij,ijk->ik',W[good],(P-s/st*Pt)[F[ids[good]]])
    E=edges(F)
    A=center(X)-center(Xt)
    return np.array([rms(V@init[1].T+init[2]-Pt),np.percentile(norm(diff,axis=1),95),
            rms(diff[f['material'][:,0]<-.5]),rms(lift),
            100*rms((length(P,E)-length(Pt,E))/length(V,E)),rms(A-Aprev)]),A
