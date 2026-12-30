import numpy as np
from phantoms import edges,norm,unit

def score(raw,truth):
    x,ns,t,f,area,K,vol,modes,targets,bary,phases,_=truth
    n=len(x)
    fields=np.array(raw.split(),dtype=float).reshape(2,3*n,2)
    if not np.isfinite(fields).all() or np.abs(fields).max()>1e6:
        raise ValueError("numerical range")
    force,U=fields
    if np.max(np.abs(force[3*ns:]))>1e-9 or np.max(np.abs(K@U-force))>1e-5:
        raise ValueError("equilibrium")
    pred=U.T.reshape(2,n,3)
    inv=np.linalg.inv(edges(x,t))
    tre=[]; gap=[]; strain=[]; jac=[]; stretch=[]
    for h in (*phases,0.):
        y=x+modes[0]+h*modes[1]
        z=x+pred[0]+h*pred[1]
        J=inv@edges(z,t)
        jac.extend(np.linalg.det(J))
        stretch.extend(np.linalg.svdvals(J).ravel())
        if h not in (-1.,0.,1.):
            continue
        err=z-y
        tre.extend(norm(np.einsum('ij,ijk->ik',bary,err[t[targets]])))
        a,b,c=y[f].transpose(1,0,2)
        normals=unit(np.cross(b-a,c-a))
        off=(err[f].mean(1)*normals).sum(1)
        gap.append(np.average(off**2,weights=area))
        G=inv@edges(err,t)
        strain.append(np.average(((G+G.transpose(0,2,1))**2).sum((1,2))*.25,weights=vol))
    excursion=2*norm(pred[1]-modes[1])
    metrics=[np.mean(tre),np.sqrt(np.mean(excursion**2)),np.sqrt(np.mean(gap)),
             np.sqrt(np.mean(strain)),np.quantile(tre,.95)]
    safety=[min(jac),max(jac),min(stretch),max(stretch)]
    return np.array(metrics),safety
