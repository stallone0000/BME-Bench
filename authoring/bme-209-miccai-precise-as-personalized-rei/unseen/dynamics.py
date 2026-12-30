"""Independent forward model and continuous release certificate."""
import numpy as np
from numpy.polynomial import chebyshev as cheb


def release_guard(densities, grades, nodes):
    # In x = 2z-1 the initial density is linear and every transition
    # has degree two. Ten evaluations recover all signed degree <= 9
    # margins, so we can check interior stationary points as well.
    total = densities.sum(axis=3)
    high = (grades == 2)[None,:,None]
    wrong = np.where(high,densities[:,:,:,0],densities[:,:,:,2])
    margin = wrong - total*(np.where(high,.20,.16)+1.e-10)
    flat = margin.reshape(10,-1)
    coef = np.linalg.solve(cheb.chebvander(nodes,9),flat).T
    ends = coef @ cheb.chebvander(np.array([-1.,1.]),9).T
    ok = (ends.max(1)<=0) & (flat.max(0)<=0)
    # |T_k| <= 1 on the full interval.
    unresolved = ok & (coef[:,0]+np.abs(coef[:,1:]).sum(1)>0)
    for i in np.flatnonzero(unresolved):
        c = coef[i]
        roots = cheb.chebroots(cheb.chebder(c))
        roots = roots.real[(np.abs(roots.imag)<1e-7) & (np.abs(roots.real)<1)]
        if len(roots) and np.max(cheb.chebval(roots,c))>0:
            ok[i] = False
    return ok.reshape(-1,3).all(1), (ends.max(1)<=0).reshape(-1,3).all(1)


def reference(tree,data,logits):
    n = len(tree['depth'])
    grades = logits[tuple(tree['state_codes'].T)].argmax(1)
    t = np.zeros(n)
    f = np.zeros(n)
    h = np.zeros(n)
    local = np.zeros((n,2))
    due = np.zeros((n,4))
    observed = np.full((n,4),-1)
    actions = np.zeros((n,4),int)
    allowed = np.zeros((n,6),bool)
    allowed[1:,5] = True
    starts = tree['layer_starts']+[n]
    branches = []
    blocked = dict(deadline_only=0, load_only=0, both=0)
    for d in range(4):
        r,j = np.nonzero(~tree['used_mask'][starts[d]:starts[d+1]])
        r += starts[d]
        p = tree['prev_plane'][r]
        b = j//2
        key = d,p,j
        temp = np.minimum(1,h[r]+local[r,b])
        strain = data['strain'][p,j]
        ids = tree['children'][r,j]
        branches.append((r,key,ids,temp,strain))
        for k,child in enumerate(ids.T):
            dt = data['seconds'][key][:,k]
            energy = data['energy'][j,k]
            t[child] = t[r]+dt
            h[child] = np.exp(-dt/data['tau'][0])*h[r]+.6*energy
            local[child] = local[r]*np.exp(-dt[:,None]/data['tau'][1])
            local[child,b] += .4*energy
            f[child] = f[r] if k==4 else np.maximum(f[r],t[child])+data['lag'][j]
            due[child] = due[r]
            due[child,d] = 0 if k==4 else f[child]
            observed[child] = observed[r]
            observed[child,d] = k
            actions[child] = actions[r]
            actions[child,d] = j+1
        late = t[ids].max(1)>data['limit']+1e-9
        hot = (h[ids]+local[ids].max(2)).max(1)>1+1e-9
        allowed[r,j+1] = ~(late|hot)
        blocked['deadline_only'] += int((late&~hot).sum())
        blocked['load_only'] += int((hot&~late).sum())
        blocked['both'] += int((late&hot).sum())
    visible = np.where(due>t[:,None]+1.e-9,np.where(observed==3,6,5),observed)
    _,groups = np.unique(np.column_stack([actions,visible]),axis=0,return_inverse=True)
    # Integrate the fixed-z joint law. Keep post-movement grade densities
    # at the quadrature nodes for a separate interval certificate.
    nodes, weights = np.polynomial.legendre.leggauss(10)
    joint = np.zeros((n,3,3,3))
    mass = np.empty((10,n,3,3))
    for i,x in enumerate(nodes):
        z = (1+x)/2
        law = np.empty_like(joint)
        law[0] = data['prior']*(1+x*data['tilt'])
        for r,key,ids,temp,strain in branches:
            base = strain @ np.array([(1-z)**2,2*z*(1-z),z*z])
            slip = base+(1-base)*.45*temp
            law[ids] = 0.
            for prefix,prob in [('',1-slip),('slip_',slip)]:
                emit = data[prefix+'emit'][key]
                move = data[prefix+'move'][key]
                evidence = law[r,None] * emit.transpose(0,3,1,2)[:,:,None]
                law[ids] += (evidence.reshape(len(r),5,9,3) @ move).reshape(-1,5,3,3,3)*prob[:,None,None,None,None]
        joint += .5*weights[i]*law
        mass[i] = law.sum(3)
    safe,endpoints = release_guard(mass,grades,nodes)
    allowed[:,0] = safe & tree['has_usable']
    blocked['interior_only'] = int((endpoints & ~safe & tree['has_usable']).sum())
    blocked['pending_rows'] = int((visible>4).any(1).sum())
    return joint,np.maximum(t,f),allowed,grades,groups.ravel(),blocked


def dispatch_error(policy,groups):
    values = policy[:,1:5]/policy.sum(1,keepdims=True)
    low = np.ones((groups.max()+1,4))
    high = np.zeros_like(low)
    np.minimum.at(low,groups,values)
    np.maximum.at(high,groups,values)
    return float((high-low).max())
