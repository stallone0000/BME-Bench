"""Online joint receiver for the two synchronized links."""
import numpy as np


def templates(a, p):
    # Current aperture applied to both sides of the memory element.
    K, C, L = a['atlas'].shape
    q = a['index'][p] - a['delay'][..., None]
    z = np.zeros((*q.shape[:2], K, C, q.shape[-1]))
    for h in (0, 1):
        u = q+h
        samples = a['atlas'][:, np.arange(C)[:, None], u.clip(0,L-1)]
        z += np.moveaxis(samples, 0, 2)*((u>=0)&(u<L))[:, :, None]
    return (z * (.5*a['gain'][:, :, None, :, None])).reshape(*z.shape[:3], -1)


from ctypes import CDLL, c_int, c_void_p
from pathlib import Path

push = CDLL(str(Path(__file__).with_name("dispatch.so"))).dispatch
push.argtypes = [c_int]*7+[c_void_p]*8
push.restype = None


def transitions(a,p,g,d,k):
    morph = a['cardio'][p,k[:,None],k]
    exit_to = (morph*a['change'][p,d[:,None],d]*a['switch'][p,d,g[:,None],g])
    return morph,exit_to


class Clock:
    def __init__(self,a,p,bank):
        G,D,_ = a['gain'].shape
        K,R = bank.shape[:2]
        Q,Z,H = a['capacity'],a['alarm']+1,a['hazard'].shape[-1]
        A,M = G*D*K,R*Q*2
        self.dims = Z,A,K,H,M
        g,d,k = np.unravel_index(np.arange(A),(G,D,K))
        self.stay,self.exit = transitions(a,p,g,d,k)
        self.haz = a['hazard'][p,d]
        self.prior = a['prior'][g]*a['entry'][d]*a['init'][k]
        self.style = a['style']
        self.Z = Z
        self.pickup = a['pickup'][p]
        burst = a['burstprob'][p,d]
        calm = (1-a['retry'][p,:,None])*(1-burst)
        self.law = np.stack((calm,1-calm),1)
        self.whiten = np.linalg.inv(np.linalg.cholesky(a['cov'][p]))
        x = templates(a,p).reshape(A,-1)
        means = x[:,None]+(x[None]-x[:,None])*a['tap'][p,d,None,None]
        self.sensor = [self.sensor_terms(means),self.sensor_terms(x[:,None])]
        # Maps from the pre-gate encoder state. Multiple inputs can feed
        # the same output after shunting or saturation.
        r,q,last = np.unravel_index(np.arange(M),(R,Q,2))
        proj = np.abs(bank@a['gates'][p].T)
        raw = (a['sensitivity'][p,d,None,None]*proj[k]).astype(int).clip(0,Q-1)
        bit = last
        count = 0
        word = np.zeros((A,M,4),int)
        for j in range(4):
            credit = np.maximum(0,raw[:,r,j]-a['dump'][p,d,None]*bit)
            bit,q = np.divmod(q+credit,Q)
            count = count+bit
            word[...,j] = last if j==3 else bit
        self.next_m = (r*Q+q)*2+bit
        self.words = np.empty((81,2,A,M))
        codes = np.indices((3,)*4).reshape(4,-1).T
        for u in range(2):
            self.words[:,u] = a['link'][p,u][word,codes[:,None,None,:]].prod(-1)
        left = np.arange(Z)[:,None,None,None]+count-a['service'][p,g,d].T[...,None]
        self.backlog = np.maximum(left,0)
        self.dst = np.ascontiguousarray(self.next_m+left.clip(0,Z-1)*A*H*M,np.int32)

    def sensor_terms(self,means):
        pairs = []
        for L in self.whiten:
            white = means.reshape(-1,means.shape[-1])@L.T
            pairs.append(((white@L).T.copy(),np.log(L.diagonal()).sum()-.5*(white**2).sum(-1)))
        return pairs

    def likelihood(self,y,first):
        B = len(y)
        Z,A,K,H,M = self.dims
        x = y[:,None]-self.pickup
        logs = np.empty((B,Z,2,A,1 if first else A))
        for u,(weight,bias) in enumerate(self.sensor[int(first)]):
            val = x@weight+bias-.5*((x@self.whiten[u].T)**2).sum(-1,keepdims=True)
            logs[:,:,u] = val.reshape(B,Z,A,-1)
        with np.errstate(divide='ignore'):
            logs += np.log(self.law)[None,:,:,:,None]
        if first:
            logs[:,1:] = -np.inf
        logs -= logs.max((1,2,3,4),keepdims=True)
        return np.exp(logs,out=logs)

    def advance(self,old,y,ids,first):
        Z,A,K,H,M = self.dims
        B = len(y)
        if first:
            old = np.zeros((B,Z,A,H,M))
            old[:,0,0,0,::M//len(self.style)] = self.style
            change,haz = self.prior,np.ones_like(self.haz)
        else:
            change,haz = self.exit.T.copy(),self.haz
        out = np.zeros_like(old)
        arrays = (old,haz,self.likelihood(y,first),change,self.stay.T.copy(),self.words[ids],self.dst,out)
        assert all(x.flags.c_contiguous for x in arrays)
        push(B,Z,A,K,H,M,int(first),*(x.ctypes.data for x in arrays))
        out /= out.sum((1,2,3,4),keepdims=True)
        return out

    def survive(self,tail):
        # tail[remaining coupon, backlog, raw buffer, age, encoder]
        Z,A,K,H,M = self.dims
        dest = np.zeros_like(tail)
        j = np.arange(A)[:,None]
        for v,z,u in np.ndindex(2,Z,2):
            bonus = int(v and z==Z-1 and u==0)
            new = np.maximum(0,self.backlog[z,u]-bonus)
            y = tail[v-bonus].transpose(0,1,3,2)[new.clip(max=Z-1),j,self.next_m]
            dest[v,z] += (self.law[z,u,:,None,None]*(new<Z)[...,None]*y).transpose(0,2,1)
        ended = self.exit @ dest[:,:,:,0,:]
        extend = (self.stay*np.kron(np.eye(A//K),np.ones((K,K)))) @ (
            np.roll(dest,-1,axis=3).reshape(2,Z,A,H*M))
        return ended[...,None,:]*self.haz[...,None]+extend.reshape(dest.shape)*(1-self.haz[...,None])


def forecast(clocks):
    Z,A,K,H,M = clocks[0].dims
    surv = np.ones((4,2,Z,A,H,M))
    pending = surv[:,1]
    groups = []
    for horizon in range(1,11):
        surv = np.stack([clocks[p%4].survive(surv[p%4]) for p in range(1,5)])
        if horizon%2==0:
            groups.append(pending-surv[:,1])
            pending = surv[:,1]
    return np.stack(groups+[pending],-1).clip(0,1).reshape(4,-1,6)


class Stream:
    def __init__(self,a,paths):
        bank = paths[:,:,-1].astype(float)
        if a['target'] in a['channels']:
            c = list(a['channels']).index(a['target'])
            bank = np.where(a['gap'],bank,a['atlas'][:,c,None])
        self.clocks = [Clock(a,p,bank) for p in range(4)]
        self.risk = forecast(self.clocks)
        self.t = 0
        self.R = len(a['style'])

    def update(self,y,symbols):
        p = self.t%4
        clock = self.clocks[p]
        Z,A,K,H,M = clock.dims
        B = len(y)
        if not self.t:
            self.state = np.empty((B,Z,A,H,M))
        ids = symbols@np.array([27,9,3,1])
        for i in range(0,B,64):
            b = slice(i,i+64)
            self.state[b] = clock.advance(self.state[b],y[b],ids[b],self.t==0)
        mass = self.state.sum((1,3)).reshape(B,A//K,K,self.R,-1,2).sum((1,5))
        risk = self.state.reshape(B,-1)@self.risk[p]
        self.t += 1
        return mass.clip(0,1),risk.clip(0,1)
