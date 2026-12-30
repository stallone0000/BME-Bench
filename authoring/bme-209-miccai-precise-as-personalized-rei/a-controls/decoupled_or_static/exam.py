import numpy as np
import torch
from .environment import Environment
from .reader import ACTION_2_VIDEO_IDX


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = data
        self.logits = logits
        self.max_step = 5
        self.reset()

    def reset(self):
        self.super_state = torch.as_tensor(self.data['bank'])
        self.current_state = torch.zeros_like(self.super_state[:, 0])
        self.state_shape = self.current_state.shape
        self.action_history = []
        return self.current_state.clone()

    def step(self, action, outcome):
        # Single-path state update. Extend for the stochastic exam.
        assert action in self.action_space.range
        with torch.no_grad():
            if 1 <= action <= 4:
                idx = ACTION_2_VIDEO_IDX[action]
                self.current_state[idx] = self.super_state[idx, outcome]
            self.action_history.append(action)
        return self.current_state.clone()

    def joint(self):
        from math import comb
        x = self.data
        # Unnormalized density in the Bernstein basis on the patient interval.
        poly = (x['prior'] * (1 + np.array([-1.,1.])[:,None,None,None]*x['tilt']))[None]
        clean = poly.copy()
        self.density, self.charge = [], []
        free = np.ones((1,4),bool)
        plane = np.zeros(1,int)
        t = np.zeros(1)
        finish = np.zeros(1)
        loads = np.zeros((1,3))
        codes = np.full((1,4),4)
        ready = np.zeros((1,4))
        order = np.zeros(1,int)
        self.edges, self.groups, self.paths = [], [], []
        for d in range(5):
            # Elevate evidence and the charged energy density to degree nine.
            n = poly.shape[1]-1
            E = np.zeros((n+1,10))
            for r in range(n+1):
                for k in range(10-n):
                    E[r,r+k] = comb(n,r)*comb(9-n,k)/comb(9,r+k)
            mass = poly.sum((3,4))
            self.density.append(np.einsum('irg,rl->igl',mass,E))
            if d:
                paid = (2.5*mass-1.5*clean.sum((3,4))) * energy[:,None,None]
                self.charge.append(np.einsum('irg,rl->igl',paid,E))
            pending = ready > t[:,None]+1e-9
            public = np.where(pending, np.where(codes==3,6,5), codes)
            _, ids = np.unique(order*2401 + public @ (7**np.arange(4)), return_inverse=True)
            self.groups.append(ids.ravel())
            grade = self.logits[tuple(codes.T)].argmax(1)
            safe = (codes!=4).any(1) & robust(poly.sum(-1),grade)
            self.paths.append((poly.mean(1),grade,safe,np.maximum(t,finish)))
            if d==4:
                break
            parent, slot = np.where(free)
            prev = plane[parent]
            b = 1+slot//2
            s = x['seconds'][d,prev,slot]
            e = x['energy'][slot]*x['gain'][slot]
            energy = e.ravel()
            old = loads[parent]
            new = old[:,None,:]*np.exp(-s[:,:,None]/x['tau'][[0,1,1]])
            new[:,:,0] += .6*e
            new[np.arange(len(b)),:,b] += .4*e
            clock = t[parent,None]+s
            legal = ((clock<=x['limit']+1e-9) &
                     (new[:,:,0]+new[:,:,1:].max(2)<=1+1e-9)).all(1)
            self.edges.append((parent,slot,legal))
            stress = np.minimum(1,old[:,0]+loads[parent,b])
            q = 1-(1-x['strain'][prev,slot])*(1-.45*stress[:,None])
            n = poly.shape[1]-1
            nxt = np.zeros((len(b),5,n+3,3,3,3))
            untouched = np.zeros_like(nxt)
            damaged = 1-(1-q)*(1-x['relapse'][prev,slot,None])
            for mode, mixture, source in [('',1-q,clean),('',1-damaged,poly-clean),
                                          ('slip_',q,clean),('slip_',damaged,poly-clean)]:
                kernel = np.einsum('iywk,ikwv->ikywv',x[mode+'emit'][d,prev,slot],
                                   x[mode+'move'][d,prev,slot])
                advanced = np.einsum('iagyw,ikywv->ikagyv',source[parent],kernel)
                for m in range(3):
                    factors = np.array([comb(n,r)*comb(2,m)/comb(n+2,r+m) for r in range(n+1)])
                    weight = mixture[:,m,None]*factors
                    term = advanced*weight[:,None,:,None,None,None]
                    nxt[:,:,m:m+n+1] += term
                    if mode=='' and source is clean:
                        untouched[:,:,m:m+n+1] += term
            clean = untouched.reshape(-1,n+3,3,3,3)
            poly = nxt.reshape(-1,n+3,3,3,3)
            loads = new.reshape(-1,3)
            par, j = parent.repeat(5), slot.repeat(5)
            row = np.arange(len(j))
            k = row%5
            t = clock.ravel()
            finish = np.where(k==4,finish[par],np.maximum(t,finish[par])+x['lag'][j]+x['extra'][j,k])
            ready = ready[par]
            ready[row,j] = np.where(k==4,0,finish)
            order = 5*order[par]+j+1
            codes = codes[par]
            codes[row,j] = k
            free = free[par]
            free[row,j] = False
            plane = 1+j//2
        return np.concatenate([p[0] for p in self.paths])

    def losses(self,joint):
        x = self.data
        _,grade,ok,t = [np.concatenate(v) for v in zip(*self.paths)]
        mass = joint.sum(-1)
        reach = mass.sum(2)
        severe = mass[:,:,2]/mass[0,:,2]
        error = (mass*np.abs(grade[:,None,None]-np.arange(3))).sum(2)
        missed = severe*(grade!=2)[:,None]
        z = np.zeros_like(reach)
        time = reach*(t+1.5*np.maximum(t-x['regular'],0))[:,None]
        def coeff(num,den):
            return np.concatenate([np.stack(num,2)/x['budget'],np.stack(den,2)],1).reshape(len(t),24)
        return (coeff([error,missed,z,time],[reach,severe,reach,reach]),
                coeff([z,z,reach,time],[z,z,reach,reach]),ok)

    def policy(self,joint):
        from scipy.optimize import linprog, OptimizeWarning
        from scipy.sparse import coo_matrix, vstack, hstack
        import warnings

        A,R,ok = self.losses(joint)
        n = len(ok)
        # Every row inherits the path weight of its parent's dispatch.
        # Variable 0 is the unit weight entering the root.
        incoming = np.full(n,-1)
        incoming[0] = 0
        dispatch = np.full((n,4),-1)
        parent = np.zeros(n,int)
        offsets = np.cumsum([0]+list(map(len,self.groups)))
        count = 1
        for d,(p,j,legal) in enumerate(self.edges):
            rows = offsets[d]+p
            uid = 4*self.groups[d][p]+j
            can = np.ones(uid.max()+1,bool)
            can[uid[~legal]] = False
            # Choose a scout by turnaround, then finish the same plane.
            x = self.data
            latency = x['seconds'][0,0].mean(-1)+x['lag']+x['extra'].mean(1)
            first = latency.argmin()
            other = 2-2*(first//2)
            third = other+latency[other:other+2].argmin()
            plan = [first,first^1,third,third^1]
            take = (j==plan[d]) & can[uid] & (incoming[rows]>=0)
            ids,rev = np.unique(uid[take],return_inverse=True)
            dispatch[rows[take],j[take]] = count+rev.ravel()
            count += len(ids)
            children = slice(offsets[d+1], offsets[d+2])
            parent[children] = rows.repeat(5)
            incoming[children] = dispatch[rows,j].repeat(5)
        live = np.flatnonzero(incoming>=0)
        eligible = np.flatnonzero(ok & (incoming>=0))
        size = count+len(eligible)
        def indicator(i,j):
            return coo_matrix((np.ones(len(i)),(i,j)),shape=(n,size)).tocsr()
        rr,jj = np.where(dispatch>=0)
        end = indicator(live,incoming[live])-indicator(rr,dispatch[rr,jj])
        release = indicator(eligible,np.arange(count,size))
        referral = end-release
        coeff = (release.T@A+referral.T@R).T
        num,den = np.split(coeff,2)
        # A descendant burst contributes to the remaining cost of every
        # intermediate ancestor. Group *after* tracing back the full row.
        charges = np.concatenate([np.zeros((1,3,10))]+self.charge)
        blocks = [(-referral[live[1:]]).tocsr()]
        for d in (1,2,3):
            lo,hi = offsets[d:d+2]
            rows = np.flatnonzero((incoming[lo:hi]>=0)&(dispatch[lo:hi]>=0).any(1))+lo
            if not len(rows):
                continue
            _,first,inv = np.unique(self.groups[d][rows-lo],return_index=True,return_inverse=True)
            grp = np.full(n,-1)
            grp[rows] = inv.ravel()
            mass = np.zeros((len(first),3,10))
            np.add.at(mass,grp[rows],self.density[d][rows-lo])
            entries = []
            for depth in range(d+1,5):
                future = live[(live>=offsets[depth])&(live<offsets[depth+1])]
                ancestor = future
                for _ in range(depth-d):
                    ancestor = parent[ancestor]
                g = grp[ancestor]
                assert (g>=0).all()
                entries.append((g,incoming[future],charges[future]))
            # Bernstein convex-hull condition on each half interval.
            basis = np.eye(10)
            left,right = [basis[:,0]],[basis[:,-1]]
            for _ in range(9):
                basis = .5*(basis[:,1:]+basis[:,:-1])
                left.append(basis[:,0])
                right.append(basis[:,-1])
            grid = np.stack(left+right[-2::-1],1)
            def project(a):
                return (a @ grid).reshape(len(a),-1)
            total = project(mass)
            cap = self.data['reserve'][d-1]-2e-6
            entries.append((np.arange(len(first)),incoming[rows[first]],-cap*mass))
            g,col,values = map(np.concatenate,zip(*entries))
            val = project(values)/total[g]
            m = val.shape[1]
            block = coo_matrix((val.ravel(),((g[:,None]*m+np.arange(m)).ravel(),
                                              col.repeat(m))),shape=(m*len(first),size)).tocsr()
            if d == 3:
                # A single slot remains. All conditional constraints
                # for a group reduce to the most costly scenario.
                worst = np.asarray(block.maximum(0).sum(1)).reshape(-1,m).argmax(1)
                block = block[np.arange(len(first))*m+worst]
            blocks.append(block)
        fixed = vstack(blocks[:1],format='csr')
        cuts = vstack(blocks[1:],format='csr') if len(blocks)>1 else fixed[:0]
        active = np.zeros(cuts.shape[0],bool)
        # Minimize the worst excess at a trial score. Update the ratio
        # using the realized denominators of the previous feasible plan.
        target = 1.
        eq = hstack([end[0],np.zeros((1,1))])

        obj = np.r_[np.zeros(size),1.]
        for _ in range(80):
            constraints = vstack([fixed,cuts[active]])
            rhs = np.zeros(constraints.shape[0]+len(num))
            augmented = hstack([constraints,np.zeros((constraints.shape[0],1))])
            inequalities = vstack([augmented,coo_matrix(np.c_[num-target*den,-np.ones(len(num))])])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',OptimizeWarning)
                result = linprog(obj,A_ub=inequalities,b_ub=rhs,A_eq=eq,b_eq=[0.],
                    bounds=[(1,1)]+[(0,None)]*(size-1)+[(None,None)],method='highs-ds',
                    options={'threads':1,'primal_feasibility_tolerance':1e-9,
                             'dual_feasibility_tolerance':1e-9})
            if not result.success:
                raise ValueError(result.message)
            flow = result.x[:-1]
            coverage = den@flow
            new = (cuts@flow>1e-9)&~active
            active |= new
            if not new.any() and abs(result.fun)<1e-8:
                break
            if coverage.min()<1.e-9:
                target *= 1.4
            else:
                target = np.max((num@flow)/coverage)
        # Compute identical dispatch entries for all completions, even
        # when a nearly binding inequality has a small LP residual.
        policy = np.zeros((n,6))
        norm = np.zeros(n)
        norm[live] = flow[incoming[live]]
        norm[norm<1e-7] = np.inf
        policy[rr,jj+1] = np.maximum(0,flow[dispatch[rr,jj]])/norm[rr]
        policy[0] /= policy[0].sum()
        policy /= np.maximum(1.,policy.sum(1,keepdims=True))
        stop = np.maximum(0.,1-policy.sum(1))
        stop[0] = 0
        policy[:,0] = np.clip((release@flow)/norm,0,stop)
        policy[:,5] = stop-policy[:,0]
        return policy


def robust(mass,grade):
    # Convex hull bounds on the signed posterior margin, subdividing
    # only intervals whose control polygons straddle the threshold.
    severe = grade[:,None,None]==2
    risk = np.where(severe,mass[:,:,:,0],mass[:,:,:,2])
    diff = risk - np.where(severe,.20,.16)*mass.sum(-1)
    p = diff.transpose(0,2,1).reshape(-1,diff.shape[1])
    rows = np.arange(len(p))//3
    safe = np.ones(len(grade),bool)
    for _ in range(18):
        safe[rows[(p[:,[0,-1]]>0).any(1)]] = False
        idx = safe[rows] & (p.max(1)>0)
        if not idx.any():
            return safe
        p,rows = p[idx],rows[idx]
        left,right = [p[:,0]],[p[:,-1]]
        while p.shape[1]>1:
            p = .5*(p[:,1:]+p[:,:-1])
            left.append(p[:,0])
            right.append(p[:,-1])
        p = np.vstack([np.stack(left,1),np.stack(right[::-1],1)])
        rows = np.tile(rows,2)
    safe[rows] = False
    return safe
