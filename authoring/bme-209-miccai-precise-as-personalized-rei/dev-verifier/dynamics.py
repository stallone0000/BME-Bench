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
    ok,ends = nonpositive(margin,nodes)
    return ok.reshape(-1,3).all(1), ends.reshape(-1,3).all(1)


def nonpositive(margin,nodes):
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
    return ok, ends.max(1)<=0


def reference(tree,data,logits):
    n = len(tree['depth'])
    grades = logits[tuple(tree['state_codes'].T)].argmax(1)
    t = np.zeros(n)
    f = np.zeros(n)
    burst = np.zeros(n)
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
            energy = data['energy'][j,k]*data['gain'][j,k]
            burst[child] = energy
            t[child] = t[r]+dt
            h[child] = np.exp(-dt/data['tau'][0])*h[r]+.6*energy
            local[child] = local[r]*np.exp(-dt[:,None]/data['tau'][1])
            local[child,b] += .4*energy
            f[child] = f[r] if k==4 else np.maximum(f[r],t[child])+data['lag'][j]+data['extra'][j,k]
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
    cost = np.empty((10,n,3))
    for i,x in enumerate(nodes):
        z = (1+x)/2
        intact = np.zeros_like(joint)
        impaired = np.zeros_like(joint)
        intact[0] = data['prior']*(1+x*data['tilt'])
        for r,key,ids,temp,strain in branches:
            base = strain @ np.array([(1-z)**2,2*z*(1-z),z*z])
            slip = base+(1-base)*.45*temp
            recurring = slip+(1-slip)*data['relapse'][key[1],key[2]]
            def transition(inflow,prefix):
                emit = data[prefix+'emit'][key]
                move = data[prefix+'move'][key]
                evidence = inflow[:,None] * emit.transpose(0,3,1,2)[:,:,None]
                return (evidence.reshape(len(r),5,9,3) @ move).reshape(-1,5,3,3,3)
            s = slip[:,None,None,None]
            u = recurring[:,None,None,None]
            intact[ids] = transition(intact[r]*(1-s),'')
            impaired[ids] = (transition(impaired[r]*(1-u),'') +
                             transition(intact[r]*s+impaired[r]*u,'slip_'))
        law = intact+impaired
        cost[i] = (intact+2.5*impaired).sum((2,3))*burst[:,None]
        joint += .5*weights[i]*law
        mass[i] = law.sum(3)
    safe,endpoints = release_guard(mass,grades,nodes)
    allowed[:,0] = safe & tree['has_usable']
    blocked['interior_only'] = int((endpoints & ~safe & tree['has_usable']).sum())
    blocked['pending_rows'] = int((visible>4).any(1).sum())
    groups = groups.ravel()
    common = np.ones((groups.max()+1,4),bool)
    np.minimum.at(common,groups,allowed[:,1:5])
    blocked['hidden_heat'] = int((allowed[:,1:5]&~common[groups]).sum())
    allowed[:,1:5] = common[groups]
    return joint,np.maximum(t,f),allowed,grades,groups,blocked,(nodes,mass.sum(3),cost,branches)


def excess(tree,data,policy,groups,aux):
    nodes,mass,cost,branches = aux
    # At each full prefix retain the unnormalized density times the
    # remaining expected cost. Action weights exclude the imposed past.
    pi = policy / policy.sum(1,keepdims=True)
    tail = np.zeros_like(cost)
    failures = []
    for r,key,ids,_,_ in branches[:0:-1]:
        d,_,j = key
        continuation = (tail[:,ids]+cost[:,ids]).sum(2)*pi[r,j+1][None,:,None]
        np.add.at(tail.transpose(1,0,2),r,continuation.transpose(1,0,2))
        rows = np.flatnonzero(tree['depth']==d)
        _,idx = np.unique(groups[rows],return_inverse=True)
        cap = data['reserve'][d-1]+1e-7
        residual = tail[:,rows]-cap*mass[:,rows]
        test = np.zeros((idx.max()+1,10,3))
        np.add.at(test,idx.ravel(),residual.transpose(1,0,2))
        ok,end = nonpositive(test.transpose(1,0,2),nodes)
        failures.append(dict(depth=int(d),violations=int((~ok).sum()),
                             interior_only=int((~ok & end).sum())))
    return failures


def dispatch_error(policy,groups):
    values = policy[:,1:5]/policy.sum(1,keepdims=True)
    low = np.ones((groups.max()+1,4))
    high = np.zeros_like(low)
    np.minimum.at(low,groups,values)
    np.maximum.at(high,groups,values)
    return float((high-low).max())
