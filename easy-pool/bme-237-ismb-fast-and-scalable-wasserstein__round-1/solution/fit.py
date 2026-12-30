# Modified 2026-12-30, GPL-3.0. Deterministic distance calibration.
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit
from numba import njit
import math
from .geometry import Geometry



def optical(data, geom, order):
    ref = data['reporter']
    b = np.einsum('gnd,gd->gn',data['x'],ref) + data['bias'][:,None]
    gain = np.einsum('gnd,gd->gn',geom.direction,ref)
    initial = np.stack([geom.score,b],1)
    rate = np.stack([np.ones_like(gain),gain],1)
    select = lambda x: np.take_along_axis(x,order[:,None],axis=2)[:,None,:,None,:]
    sd = data['sigma'][:,None,:,None,None]
    centers = (data['edge'][:,None,:,:,None]-select(initial))/sd
    return centers, select(rate)/sd


@njit
def integrate(step, center, rate):
    """Single pass over Gaussian cuts, including both exterior bins."""
    g,d,n = step.shape
    c = center.shape[3]
    prob = np.zeros((g,d,2,c+1))
    deriv = np.empty((g,d,2,c+1,n))
    for l in range(g):
        for j in range(d):
            for p in range(2):
                for i in range(n):
                    gain = rate[l,0,p,0,i]
                    shift = gain*step[l,j,i]
                    prev = old = 0.
                    for b in range(c):
                        z = center[l,0,p,b,i]-shift
                        if z > 9.:
                            f,v = 1.,0.
                        elif z < -9.:
                            f,v = 0.,0.
                        else:
                            f = .5*math.erfc(-.7071067811865475*z)
                            v = (-.3989422804014327/n)*gain*math.exp(-.5*z*z)
                        prob[l,j,p,b] += (f-prev)/n
                        deriv[l,j,p,b,i] = v-old
                        prev,old = f,v
                    prob[l,j,p,c] += (1-prev)/n
                    deriv[l,j,p,c,i] = -old
    return prob,deriv


def hist(step, partial, basis, optics, mix):
    # The two marginal laws share the same mass points and dose fractions.
    prob,deriv = integrate(step,*optics)
    g,d,p,b,n = deriv.shape
    chain = partial[:,:,:,:,None]*basis
    jac = deriv.reshape(g,d,p*b,n) @ chain.transpose(0,1,3,2,4).reshape(g,d,n,-1)
    return (mix @ prob.reshape(g,d,-1),
            (mix @ jac.reshape(g,d,-1)).reshape(g,len(mix)*p*b,-1))


def kinetics(params, basis, records, endpoint=False):
    """Integrate the lag compartment and its sensitivities over each interval."""
    k,mid,h,tau = (params @ basis.T).transpose(1,0,2)[:,:,None,:]
    k,h,tau = np.exp(k),np.exp(h),np.exp(tau)
    activity = cumulative = da = dc = 0.
    for logc,dt,fraction,*_ in records:
        z = (logc[None,:,None] if endpoint else logc[None,::2,None])-mid
        z = z*h
        drive = expit(z)
        diff = activity-drive
        if not endpoint:
            grad = drive*(1-drive)
            df = np.stack([-h*grad,z*grad,np.zeros_like(z)],axis=2)
            dd = da-df
            u = dt*fraction
            r = np.exp(-u/tau)
            area = cumulative + u*drive + tau*(1-r)*diff
            grad = dc + u*df + (tau*(1-r))[:,:,None]*dd
            grad[:,:,2] += (tau*(1-r)-u*r)*diff
            hazard = k*area
            survival = 3*np.exp(-hazard)
            partial = np.concatenate([hazard[:,:,None],k[:,:,None]*grad],axis=2)
            yield 3-survival, survival[:,:,None]*partial
        r = np.exp(-dt/tau)
        cumulative = cumulative + dt*drive+tau*(1-r)*diff
        activity = drive + r*diff
        if not endpoint:
            dc = dc + dt*df+(tau*(1-r))[:,:,None]*dd
            dc[:,:,2] += (tau*(1-r)-dt*r)*diff
            da = df + r[:,:,None]*dd
            da[:,:,2] += r*dt/tau*diff
    if endpoint:
        yield -3*np.expm1(-k*cumulative)


def likelihood(params,basis,records,optics,soft):
    g = len(params)
    pairs = g//2
    cost = info = score = old_p = old_j = 0.
    for record,(step,partial) in zip(records,kinetics(params,basis,records)):
        _,_,_,mix,carry,decode,freq,total = record
        fresh,j = hist(step,partial,basis,optics,mix)
        fresh = fresh.reshape(pairs,2,-1)
        j = j.reshape(pairs,2,fresh.shape[-1],-1)
        p = (1-carry)*fresh + carry*old_p
        deriv = (1-carry)*j + carry*old_j
        old_p,old_j = fresh,j
        prob = decode @ p
        # Each observed barcode depends on both source populations.
        jac = (decode[:,:,:,None,None]*deriv[:,None]).transpose(0,1,3,2,4)
        jac = jac.reshape(pairs,2*prob.shape[-1],-1)
        weight = total/np.maximum(prob,soft)
        cost = cost - np.sum(total*freq*np.log(prob.clip(1e-18)),axis=(1,2))
        jt = (jac*weight.reshape(pairs,-1,1)).transpose(0,2,1)
        info = info + jt @ jac
        score = score + jt @ (freq-prob).reshape(pairs,-1,1)
    return cost,info,score


class Transport(Geometry):
    def setup(self,data):
        g,n = self.score.shape
        self.order = self.score.argsort(axis=1,kind='stable')
        self.sorted = np.take_along_axis(self.score,self.order,axis=1)
        self.optics = optical(data,self,self.order)
        self.history = []
        self.exposure = self.last = 0.
        modes = min(7,n)
        grid = (np.arange(n)+.5)/n
        self.basis = np.cos(np.pi*grid[:,None]*np.arange(modes))
        self.center = np.zeros((g,4,modes))
        self.center[:,:,0] = np.log([.5,1.,1.5,.55])
        self.params = self.center.copy()
        sd = np.tile([1.,.15,.085,.055,.035,.022,.013],(4,1))[:,:modes]
        sd[:,0] = [.21,.4,.25,.28]
        self.precision = np.tile(1/sd.ravel()**2,2)

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def fit_distance_function(self,data):
        if int(data['epoch']) == 0:
            self.setup(data)
        g,n = self.score.shape
        counts = data['counts']
        total = np.broadcast_to(counts.sum(-1,keepdims=True),counts.shape).reshape(g//2,2,-1)
        freq = counts.reshape(g//2,2,-1)/total
        b = data['bleed'].reshape(-1,2)
        decode = np.stack([1-b[:,0],b[:,0],b[:,1],1-b[:,1]],1).reshape(-1,2,2)
        self.exposure = data['retain']*self.exposure+data['pulse']*data['dose']
        self.history.append((np.log(self.exposure),float(data['dt']),float(data['fraction']),
                             data['mix'],float(data['carry']),decode,freq,total))
        pairs = g//2
        best = np.full(pairs,np.inf)
        lm = np.full((pairs,1),.008)
        trial = self.params.copy()
        diag = np.arange(len(self.precision))
        iterations = [14,9,8,6,6][int(data['epoch'])]
        for it in range(iterations):
            cost,info,score = likelihood(trial,self.basis,self.history,self.optics,
                                       .0005 if it==0 else 1e-7)
            delta = (trial-self.center).reshape(pairs,-1)
            cost += .5*(delta**2 @ self.precision)
            accepted = cost < best
            best[accepted] = cost[accepted]
            self.params.reshape(pairs,-1)[accepted] = trial.reshape(pairs,-1)[accepted]
            if not it:
                saved_h,saved_g = info.copy(),score.copy()
            else:
                lm = np.clip(lm*np.where(accepted[:,None],.38,6),1e-6,1.)
                saved_h[accepted] = info[accepted]
                saved_g[accepted] = score[accepted]
            delta = (self.params-self.center).reshape(pairs,-1)
            hess = saved_h.copy()
            hess[:,diag,diag] += self.precision + lm*hess[:,diag,diag]
            change = np.linalg.solve(hess,saved_g-(delta*self.precision)[...,None])[:,:,0]
            change /= np.maximum(1.,np.max(abs(change),axis=1,keepdims=True)/.45)
            trial = self.params + change.reshape(trial.shape)
        step = next(kinetics(self.params,self.basis,self.history,True))
        # Isotonic regression preserves pointwise order across dose.
        from scipy.optimize import isotonic_regression
        final = step + self.sorted[:,None]
        for i,j in zip(*np.where(np.min(np.diff(final,axis=2),axis=2)<0)):
            step[i,j] = isotonic_regression(final[i,j]).x-self.sorted[i]
        self.last = np.maximum(self.last,step.clip(0.,3.))
        return np.take_along_axis(self.last,self.order.argsort(1)[:,None],axis=2)
