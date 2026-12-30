"""Estimate a fixed orientation and a trial waveform for each active event."""
import numpy as np


def nullspace(nuisance):
    q = np.linalg.qr(nuisance, mode="complete")[0]
    return q[:, nuisance.shape[1]:].T


def locate(a, y, nuisance, count, corrupt):
    # Healthy noise coordinates are orthogonal to the coherent response.
    p = nullspace(nuisance)
    u = np.linalg.svd(p @ y, full_matrices=False)[0]
    noise = u[:, count+corrupt:].T @ p
    dist = np.linalg.norm(noise,axis=0)/np.linalg.norm(p,axis=0)
    dropped = dist.argsort()[:corrupt]
    design = np.column_stack([nuisance,np.eye(len(y))[:,dropped]])
    p = nullspace(design)
    u = np.linalg.svd(p @ y, full_matrices=False)[0]
    noise = u[:, count:].T
    d = (p @ a).T.reshape(-1,3,len(p)).transpose(0,2,1)
    q,r = np.linalg.qr(d)
    _, v, vt = np.linalg.svd(noise @ q, full_matrices=False)
    ids = v[:,-1].argsort()[:count]
    unit = np.linalg.solve(r,vt[:,-1,:,None])[...,0]
    unit /= np.linalg.norm(unit,axis=1,keepdims=True)
    # Closely spaced sources can be indistinguishable in noise-space distance.
    # Test replacements by the unexplained power over the whole recording.
    atoms = np.einsum("imj,ij->mi",d,unit)
    obs = p @ y
    for sweep in range(4):
        changed = False
        for i in reversed(range(count)):
            others = np.delete(ids,i)
            q = np.linalg.qr(atoms[:,others])[0]
            test = atoms - q @ (q.T @ atoms)
            gain = np.sum((test.T @ obs)**2,axis=1)/np.maximum(np.sum(test**2,axis=0),1e-30)
            gain[others] = -1.
            winner = np.argmax(gain)
            if gain[winner] > gain[ids[i]] * 1.00001:
                ids[i] = winner
                changed = True
        if not changed:
            break
    return p, d[ids], ids, unit[ids], design


def refine(d, y, unit):
    # Profile out the time courses. Optimize only tangents of the unit spheres.
    for iteration in range(10):
        f = np.einsum('imj,ij->mi',d,unit)
        q,r = np.linalg.qr(f)
        time = np.linalg.solve(r,q.T @ y)
        residual = y-f @ time
        eye = np.eye(3)[np.argmin(abs(unit),axis=1)]
        v = np.cross(unit,eye)
        v /= np.linalg.norm(v,axis=1,keepdims=True)
        frame = np.stack((v,np.cross(unit,v)),axis=-1)
        deriv = (d @ frame).transpose(1,0,2).reshape(len(y),-1)
        deriv -= q @ (q.T @ deriv)
        w = time.repeat(2,axis=0)
        curvature = (deriv.T @ deriv)*(w @ w.T)
        rhs = np.sum((deriv.T @ residual)*w, axis=1)
        step = np.linalg.solve(curvature,rhs).reshape(-1,2)
        unit += np.einsum('ijk,ik->ij',frame,step)
        unit /= np.linalg.norm(unit,axis=1,keepdims=True)
        if np.max(abs(step)) < 1e-10:
            break
    f = np.einsum('imj,ij->mi',d,unit)
    time = np.linalg.lstsq(f,y,rcond=None)[0]
    return unit[:,:,None]*time[:,None,:]


def estimate(response, data, sigma, active, faults, groups):
    a,b = np.split(response,[groups*3],axis=1)
    p, blocks, ids, unit, design = locate(a,data,b,active,faults)
    x = np.zeros((groups,3,data.shape[1]))
    x[ids] = refine(blocks,p @ data,unit)
    x = x.reshape(3*groups,-1)
    h = np.linalg.lstsq(design,data-a @ x,rcond=None)[0][:b.shape[1]]
    return x,h
