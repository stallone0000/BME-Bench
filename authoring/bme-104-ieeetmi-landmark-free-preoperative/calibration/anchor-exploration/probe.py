import numpy as np
from phantom import *
def probe(raw,P,R,t,scale,keep,spikes,bad,bary,hit,X,b,l):
    V,F=raw['V'],raw['F']
    D=np.concatenate([raw['bulk'],raw['gate'][:,None,None]*raw['local']],axis=2)
    E=X-V-D@np.r_[b,l]
    sel=keep & ~spikes
    idx=F[hit[sel]]
    A,B,C=P[idx].transpose(1,0,2)
    n=unit(np.cross(B-A,C-A))
    def interp(v):
        return np.einsum('ij,ij...->i...',bary[sel],v[idx])
    Y=interp(P)
    ray=Y/Y[:,2:]
    e=scale*raw['depth'][sel]-Y[:,2]
    T=np.broadcast_to(np.eye(3),D.shape[:2]+(3,))
    G=np.concatenate([T,np.cross(T,X[:,:,None],axis=1),D,V[:,:,None]],axis=2)
    J=np.einsum('ij,ijk->ik',n@R,interp(G))
    q,s=np.linalg.qr(J,mode='reduced')
    inv=np.linalg.inv(s)
    dc=inv@(q.T@((n*ray).sum(1)*e+np.sum(n@R*interp(E),axis=1)))
    err=norm(G[:,:,:-1]@dc[:-1]-E+X*dc[-1,None]+(t@R)*dc[-1])
    gain=np.linalg.svd((G.reshape(-1,29)@inv),compute_uv=False)[0]*np.sqrt(len(J)/len(V))
    good=~bad & ~spikes[keep][raw['sample']]
    ids=F[hit[keep][raw['sample'][good]]]
    H=np.einsum('ij,ijkm->ikm',bary[keep][raw['sample'][good]],G[ids]).reshape(-1,29)
    def hitmap(v): return np.einsum("ij,ij...->i...",bary[keep][raw["sample"][good]],v[ids])
    U=hitmap(P)
    M=hitmap(D).reshape(-1,22)
    qq=np.stack([D[:,0,0],-D[:,1,0],-D[:,2,1]],1)/1.15
    modes=np.concatenate([np.eye(3)*f(6*qq)[:,:,None] for f in [np.sin,np.cos]],2)
    M=np.c_[M,hitmap(modes).reshape(-1,6)]
    Z=np.kron(np.c_[np.ones(len(U)),(U-U.mean(0))/50],np.eye(3))
    W=np.c_[M,Z]
    sv=np.linalg.svd(W,compute_uv=False)[-1]/np.sqrt(len(U))
    L=np.linalg.lstsq(W,hitmap(E).ravel(),rcond=None)[0]
    anchor=np.linalg.norm(hitmap(V).ravel()-W[:,:31]@np.linalg.lstsq(W[:,:31],hitmap(V).ravel(),rcond=None)[0])/np.sqrt(len(U))
    return [sv,anchor,good.sum(),abs(e.mean()),np.std(e),abs(np.sum(V*E)/np.sum(V*V))*100,np.mean(spikes[keep]),np.max(abs(e))]
    return [len(J),good.sum(),1/(abs(s[-1,-1])**-1*np.sqrt(len(J))),np.linalg.svd(H,compute_uv=False)[-1]/np.sqrt(good.sum()),abs(e.mean()),np.std(e),abs(dc[-1])*100,np.percentile(err,95),gain,abs(np.sum(V*E)/np.sum(V*V))*100]
src=open('/tests/phantom.py').read().replace('return raw,(V@R.T+t,P,scale,clean)','return probe(raw,P,R,t,scale,keep,spikes,bad,bary,hit,X,b,l)')
exec(src)
v=np.array([acquisition(*divmod(i,3)) for i in range(36)])
for x in [v.min(0),v.mean(0),v.reshape(12,3,-1).mean(1).max(0),v.max(0)]:print(x)
