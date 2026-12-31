"""Independent array implementation of the published diagnostics."""
import numpy as np

def truth(d,u):
    j = d.edge_index[1].reshape(-1,13)
    dp = d.pos[j]-d.pos[:,None]
    dr = dp/(dp**2).sum(2,keepdims=True)
    jac = np.einsum("nki,nkj->nij",u[j]-u[:,None],dr)/13
    lap = np.einsum("nkij,nkj->ni",jac[j]-jac[:,None],dr)/13
    n = d.normal[d.wall]
    traction = .004*np.einsum("nij,nj->ni",jac[d.wall],n)
    return (np.trace(jac,axis1=1,axis2=2),1060*np.einsum("nij,nj->ni",jac,u)-.004*lap,
            traction-n*(traction*n).sum(1,keepdims=True))

def score(d,v,result):
    u = result[0]
    diag = truth(d,u)
    for x,y in zip(result[1:],diag,strict=True):
        assert np.allclose(x,y,rtol=1e-9,atol=1e-8)
    speed = np.linalg.norm(u,axis=1)
    leak = abs(np.bincount(d.section,d.area*(u@d.axes[:,2]))/d.flux-1).max()
    checks = [speed.max(),speed[d.wall].max(),leak]
    R = d.radius[d.section]
    U = d.flux/(np.pi*R**2)
    dv = u-v
    local = dv@d.axes
    secondary = local[:,:2] - d.slope*local[:,2:]
    c,m,t = (a-b for a,b in zip(diag,truth(d,v)))
    norm = np.linalg.norm
    return [norm(dv)/norm(v),np.sqrt(np.mean((secondary**2).sum(1)/U**2)),
            np.mean(norm(t,axis=1)*(R/U)[d.wall]/.004),
            np.mean(abs(c)*R/U),np.mean(norm(m,axis=1)*R/U**2/1060)],checks
