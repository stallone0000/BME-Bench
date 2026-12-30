import numpy as np
from scipy.linalg import solve
from scipy.sparse import block_diag,csr_matrix
from .tdcr_robot import TDCRRobot as Robot

class TrajOptimizer:
    def __init__(self,case):
        self.c=case

    def optimize_tip_traj_follow(self):
        c=self.c
        n=len(c['position'])
        x=np.linspace(c['start'],c['goal'],n)
        routing=np.kron(np.tri(4),-Robot.tendon_positions.T)
        D=[np.kron(np.diff(np.eye(n),k,axis=0)*10**k,routing) for k in [1,2,3]]
        smooth=np.vstack([d/s for d,s in zip(D,[1.13,2.95,12.85])])*.41
        L=np.repeat(c['lag'],2,axis=-1)
        mappings=[]
        for scenario in range(3):
            G=block_diag(c['gain'][scenario].reshape(-1,2,2)).tocsr()
            B=np.eye(n*8)
            idx=np.arange(8,n*8)
            B[idx,idx]-=L[scenario,1:].ravel()
            B[idx,idx-8]=L[scenario,1:].ravel()
            mappings.append((G@csr_matrix(B))[:,8:-8].toarray())
        def residual(x,w,jac):
            q=Robot.respond(x,c)
            T=Robot.forward_kinematics(q)
            xyz=T[...,:3,3]
            dest=np.concatenate([c['rotation'],c['position'][...,None]],axis=2)
            scale=np.array([180/np.pi/.67/np.sqrt(2)]*3+[1/.795])
            err=(T[:,:,-1,:3,:]-dest)*scale
            r=[smooth@x.ravel(),err.ravel()]
            if jac:
                eps=1e-6
                pert=Robot.forward_kinematics(q[None]+eps*np.eye(8).reshape(8,1,1,4,2))
                d=np.moveaxis((pert-T)/eps,0,-1)
                tip=(d[:,:,-1,:3]*scale[:,None]).reshape(3,n,12,8)
                J=[smooth[:,8:-8]]+[block_diag(s)@m for s,m in zip(tip,mappings)]
            if w:
                for mat,bound in zip(D,[3.70,13.5]):
                    y=mat@x.ravel()
                    active=abs(y)>bound
                    r.append(w*(y-np.clip(y,-bound,bound))[active])
                    if jac: J.append(w*mat[active,8:-8])
                for states,maps in [(x[None],[np.eye(n*8)[:,8:-8]]),(q,mappings)]:
                    for a,m in zip(states,maps):
                        size=np.linalg.norm(a,axis=-1)
                        k,l=np.where(size>1.72)
                        if len(k):
                            r.append(w*40*(size[k,l]-1.72))
                            if jac: J.append(w*40*np.einsum('ij,ijk->ik',a[k,l]/size[k,l,None],m.reshape(n,4,2,-1)[k,l]))
                for s,m in enumerate(mappings):
                    rel=xyz[s,:, :,None,:]-c['centers'][:,None]
                    vel=np.diff(rel,axis=0)
                    f=np.clip(-np.sum(rel[:-1]*vel,-1)/np.maximum(np.sum(vel**2,-1),1e-24),0,1)
                    line=rel[:-1]+f[...,None]*vel
                    dist=np.linalg.norm(line,axis=-1)
                    gap=dist-c['radii']-4.19
                    ix=np.where(gap<0)
                    if not len(ix[0]): continue
                    r.append(w*gap[ix])
                    if jac:
                        k,l,_=ix
                        normal=line[ix]/np.maximum(dist[ix][:,None],1e-14)
                        proj=[]
                        for t in [k,k+1]:
                            grad=np.einsum('ij,ijk->ik',normal,d[s,t,l,:3,3])
                            proj.append(np.einsum('ij,ijk->ik',grad,m.reshape(n,8,-1)[t]))
                        J.append(w*(proj[0]+f[ix][:,None]*(proj[1]-proj[0])))
            r=np.concatenate(r)
            return (r,np.vstack(J)) if jac else r@r
        for weight,steps in [(0,15),(2,12),(12,12),(60,15)]:
            mu=5
            for _ in range(steps):
                r,J=residual(x,weight,True)
                dx=solve(J.T@J+mu*np.eye(J.shape[1]),-J.T@r,assume_a='pos')
                if np.max(abs(dx))<1e-6: break
                for alpha in 0.5**np.arange(9):
                    y=x.copy()
                    y[1:-1]+=alpha*dx.reshape(n-2,4,2)
                    if residual(y,weight,False)<r@r:
                        x=y
                        mu=max(.01,mu*.6)
                        break
                else: mu*=20
        return x
