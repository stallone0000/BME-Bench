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
        x = self.data
        layers = [x['prior'][None]]
        self.edges = []
        slots = np.full((1,4),4)
        free = np.ones((1,4), bool)
        plane = np.zeros(1,int)
        elapsed = np.zeros(1)
        self.paths = []
        for d in range(4):
            parent, slot = np.where(free)
            prev = plane[parent]
            times = x['seconds'][d,prev,slot]
            self.edges.append((parent,slot,elapsed[parent]+times.max(1) <= x['limit']+1e-9))
            self.paths.append((slots,elapsed))
            observation = x['emit'][d,prev,slot]
            drift = x['move'][d,prev,slot]
            step = np.einsum('ngyw,nywk,nkwv->nkgyv',layers[-1][parent],observation,drift)
            layers.append(step.reshape(-1,3,3,3))
            elapsed = (elapsed[parent,None]+times).ravel()
            par = parent.repeat(5)
            slot = slot.repeat(5)
            slots = slots[par]
            slots[np.arange(len(par)),slot] = np.arange(len(par))%5
            free = free[par]
            free[np.arange(len(par)),slot] = False
            plane = 1+slot//2
        self.paths.append((slots,elapsed))
        return np.concatenate(layers)

    def losses(self, joint):
        x = self.data
        slots, t = [np.concatenate(k) for k in zip(*self.paths)]
        y = self.logits[tuple(slots.T)].argmax(1)
        mass = joint.sum(-1)
        reach = mass.sum(2)
        post = mass/reach[:,:,None]
        allowed = (slots!=4).any(1)
        allowed &= np.where(y==2,post[:,:,0].max(1)<=.20,post[:,:,2].max(1)<=.16)
        mae = (mass * np.abs(y[:,None,None]-np.arange(3))).sum(2)
        miss = mass[:,:,2]*(y!=2)[:,None]/x['prior'][:,2].sum(1)
        duration = reach*t[:,None]
        extra = reach*np.maximum(0,t-x['regular'])[:,None]
        z = np.zeros_like(reach)
        accept = np.stack([mae,miss,z,duration+1.5*extra],2)
        refer = np.stack([z,z,reach,duration+1.5*extra],2)
        def scale(v):
            return (v/x['budget']).reshape(len(v),-1)
        return scale(accept),scale(refer),allowed

    def policy(self, joint):
        from scipy.optimize import linprog
        A,R,ok = self.losses(joint)
        A = A.reshape(len(A),3,4).mean(1)
        R = R.reshape(len(R),3,4).mean(1)
        n = len(A)
        cuts = np.cumsum([0]+[len(s) for s,_ in self.paths])
        idx = np.arange(n)
        depth = 4

        def price(weights):
            # Expected costs already include the exogenous path likelihood.
            a,r = A@weights, R@weights
            a[~ok] = np.inf
            r[0] = np.inf
            act = np.where(a<r,0,5)
            value = np.minimum(a,r)
            for d in reversed(range(depth)):
                p,j,legal = self.edges[d]
                cost = np.full((len(self.paths[d][0]),6),np.inf)
                cost[:,0] = a[cuts[d]:cuts[d+1]]
                cost[:,5] = r[cuts[d]:cuts[d+1]]
                children = value[cuts[d+1]:cuts[d+2]].reshape(-1,5)
                cost[p,j+1] = np.where(legal,children.sum(1),np.inf)
                chosen = cost.argmin(1)
                act[cuts[d]:cuts[d+1]] = chosen
                value[cuts[d]:cuts[d+1]] = cost[np.arange(len(p)//(4-d)),chosen]
            # Behavioural realization of a deterministic column.
            live = np.zeros(n,bool)
            live[0] = True
            for d in range(depth):
                p,j,_ = self.edges[d]
                row = cuts[d]+p
                live[cuts[d+1]:cuts[d+2]] = np.repeat(live[row] & (act[row]==j+1),5)
            score = A[live & (act==0)].sum(0) + R[live & (act==5)].sum(0)
            return score,(idx[live],act[live])

        k = A.shape[1]
        weights = np.ones(k)/k
        costs, columns = [], []
        for it in range(120):
            score,column = price(weights)
            if it and score@weights >= lp.fun-2e-6:
                break
            costs.append(score)
            columns.append(column)
            # The restricted master balances all cohort/endpoint pairs.
            m = len(costs)
            lp = linprog(np.r_[np.zeros(m),1.],
                         A_ub=np.column_stack((np.asarray(costs).T,-np.ones(k))),
                         b_ub=np.zeros(k), A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],
                         method='highs-ds')
            if not lp.success:
                raise ValueError(lp.message)
            weights = -lp.ineqlin.marginals
        prob = np.zeros((n,6))
        for w,(rows,actions) in zip(lp.x[:-1],columns):
            if w>0:
                prob[rows,actions] += w
        prob[prob.sum(1)==0,5] = 1
        return prob/prob.sum(1,keepdims=True)
