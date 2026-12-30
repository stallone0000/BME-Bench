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
            e = x['energy'][slot]
            old = loads[parent]
            new = old[:,None,:]*np.exp(-s[:,:,None]/x['tau'][[0,1,1]])
            new[:,:,0] += .6*e
            new[np.arange(len(b)),:,b] += .4*e
            clock = t[parent,None]+s
            legal = ((clock<=x['limit']+1e-9) &
                     (new[:,:,0]+new[:,:,1:].max(2)<=1+1e-9)).all(1)
            # Fix the order before the first observation. Scan the fastest
            # initial slot first, finish that plane, then repeat for the other.
            latency = x['seconds'][0,0].mean(-1) + x['lag']
            first = int(latency.argmin())
            other = 2 - 2*(first//2)
            third = other + int(latency[other:other+2].argmin())
            plan = [first, first^1, third, third^1]
            self.edges.append((parent,slot,legal & (slot==plan[d])))
            stress = np.minimum(1,old[:,0]+loads[parent,b])
            q = 1-(1-x['strain'][prev,slot])*(1-.45*stress[:,None])
            n = poly.shape[1]-1
            nxt = np.zeros((len(b),5,n+3,3,3,3))
            for mode, mixture in [('',1-q),('slip_',q)]:
                kernel = np.einsum('iywk,ikwv->ikywv',x[mode+'emit'][d,prev,slot],
                                   x[mode+'move'][d,prev,slot])
                advanced = np.einsum('iagyw,ikywv->ikagyv',poly[parent],kernel)
                for m in range(3):
                    factors = np.array([comb(n,r)*comb(2,m)/comb(n+2,r+m) for r in range(n+1)])
                    weight = mixture[:,m,None]*factors
                    nxt[:,:,m:m+n+1] += advanced*weight[:,None,:,None,None,None]
            poly = nxt.reshape(-1,n+3,3,3,3)
            loads = new.reshape(-1,3)
            par, j = parent.repeat(5), slot.repeat(5)
            row = np.arange(len(j))
            k = row%5
            t = clock.ravel()
            finish = np.where(k==4,finish[par],np.maximum(t,finish[par])+x['lag'][j])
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
        from scipy.optimize import linprog
        A,R,ok = self.losses(joint)
        cuts = np.cumsum([0]+list(map(len,self.groups)))
        depth = 4

        def price(weights):
            # The drain decision is made before disposition. All hidden
            # completions of one public prefix share the dispatch action.
            a,r = np.einsum('ij,j->i',A,weights), np.einsum('ij,j->i',R,weights)
            a[~ok] = np.inf
            r[0] = np.inf
            act = np.where(a<r,0,5)
            value = np.minimum(a,r)
            for d in reversed(range(depth)):
                ids = self.groups[d]
                sl = slice(cuts[d],cuts[d+1])
                p,j,legal = self.edges[d]
                children = value[cuts[d+1]:cuts[d+2]].reshape(-1,5)
                cost = np.full((len(ids),5),np.inf)
                cost[:,0] = value[sl]
                cost[p,j+1] = np.where(legal,children.sum(1),np.inf)
                totals = np.zeros((ids.max()+1,5))
                np.add.at(totals,ids,cost)
                chosen = totals.argmin(1)[ids]
                act[sl] = np.where(chosen,chosen,act[sl])
                value[sl] = cost[np.arange(len(ids)),chosen]
            live = np.zeros(len(A),bool)
            live[0] = True
            for d in range(depth):
                p,j,_ = self.edges[d]
                row = cuts[d]+p
                live[cuts[d+1]:cuts[d+2]] = np.repeat(live[row] & (act[row]==j+1),5)
            score = A[live & (act==0)].sum(0)+R[live & (act==5)].sum(0)
            return score,(np.flatnonzero(live),act[live])

        # Fractional minimax over randomized plans. At fixed trial ratio
        # the excess numerator over target times coverage is linear.
        mapping = np.eye(12)
        k = len(mapping)
        target = 1.
        costs,columns = [],[]
        dual = np.ones(k)/k
        for it in range(200):
            w = dual @ mapping
            weights = np.r_[w,-target*w]
            score,column = price(weights)
            costs.append(score)
            columns.append(column)
            m = len(costs)
            num,den = np.split(np.asarray(costs),2,axis=1)
            num,den = num@mapping.T,den@mapping.T
            lp = linprog(np.r_[np.zeros(m),1.],
                         A_ub=np.column_stack(((num-target*den).T,-np.ones(k))),
                         b_ub=np.zeros(k),A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],
                         bounds=[(0,None)]*m+[(None,None)],method='highs-ds',
                         options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            if not lp.success:
                raise ValueError(lp.message)
            mix = lp.x[:-1]
            if abs(lp.fun)<1e-7 and score@weights>=-2e-7:
                break
            dual = -lp.ineqlin.marginals
            if abs(lp.fun)>1e-7 and (mix@den).min()>1e-8:
                target = ((mix@num)/(mix@den)).max()
        prob = np.zeros((len(A),6))
        for w,(rows,actions) in zip(mix,columns):
            if w>0:
                prob[rows,actions] += w
        prob[prob.sum(1)==0,5] = 1
        return prob/prob.sum(1,keepdims=True)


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
