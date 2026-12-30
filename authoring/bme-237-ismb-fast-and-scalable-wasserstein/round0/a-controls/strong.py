# Modified 2026-12-30, GPL-3.0. Deterministic distance calibration.
import numpy as np
from scipy.special import expit, ndtr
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


def hist(step, partial, basis, optics, mix):
    # The two marginal laws share the same mass points and dose fractions.
    center, rate = optics
    arg = center - rate*step[:,:,None,None,:]
    cdf = ndtr(arg).mean(-1)
    prob = np.diff(cdf,axis=3,prepend=0.,append=1.)
    flux = (-.3989422804014327/step.shape[-1])*rate*np.exp(-.5*arg**2)
    deriv = np.diff(flux,axis=3,prepend=0.,append=0.)
    g,d,p,b,n = deriv.shape
    chain = partial[:,:,:,:,None]*basis
    jac = deriv.reshape(g,d,p*b,n) @ chain.transpose(0,1,3,2,4).reshape(g,d,n,-1)
    return (mix @ prob.reshape(g,d,-1),
            (mix @ jac.reshape(g,d,-1)).reshape(g,len(mix)*p*b,-1))


def project(step,score):
    # Orthogonal projection onto increasing chains, alternating rank and dose.
    from scipy.optimize import isotonic_regression
    step = step.clip(0.,6.)
    for _ in range(8):
        final = step + score[:,None]
        bad = np.min(np.diff(final,axis=2),axis=2)<-1e-12
        if not bad.any():
            break
        for i,j in zip(*np.where(bad)):
            step[i,j] = isotonic_regression(final[i,j]).x - score[i]
        step = np.maximum.accumulate(step.clip(0.,6.),axis=1)
    return step


class Transport(Geometry):
    def fit_distance_function(self, data):
        order = self.score.argsort(axis=1)
        score = np.take_along_axis(self.score,order,axis=1)
        g,n = score.shape
        optics = optical(data,self,order)
        logd = np.log(data['dose'])
        mix = data['mix']
        count = data['counts'].astype(float)
        total = np.broadcast_to(count.sum(-1,keepdims=True),count.shape).reshape(g,-1)
        freq = count.reshape(g,-1)/total
        k = 7
        grid = (np.arange(n)+.5)/n
        basis = np.cos(np.pi*grid[:,None]*np.arange(k))
        # Smooth per-exposure nonparametric transport using both channels.
        center = np.zeros((5,k))
        prior = np.tile([1.,.23,.115,.065,.045,.026,.015],(5,1))
        penalty = 1/prior.ravel()**2
        params = np.tile(center,(g,1,1))
        # Coarse per-gate dose fit from score means before local inversion.
        b = data['edge'][:,0]
        width = np.diff(b,axis=1)[:,:1]
        mid = np.column_stack((b-width,b[:,-1:])) + .5*width
        mu = (count[:,:,0] @ mid[:,:,None])[:,:,0] / count[:,:,0].sum(-1)
        mass = mu - score.mean(1,keepdims=True)
        shifts, slopes = np.meshgrid(np.linspace(-1.3,1.3,27),np.linspace(-.6,1.2,19))
        table = expit(np.exp(slopes.ravel()[:,None])*(logd[None,::2]-shifts.ravel()[:,None]))
        mixed = table@mix.T
        peak = ((mass@mixed.T)/(mixed**2).sum(1)).clip(.7,3.2)
        loss = np.sum((peak[...,None]*mixed-mass[:,None])**2,axis=2)
        pick = loss.argmin(1)
        params[:,:,0] = peak[np.arange(g),pick,None]*table[pick]
        best = np.full(g,np.inf)
        stored = params.copy()
        start = params.copy()
        partial = np.broadcast_to(np.eye(5)[None,:,:,None],(g,5,5,n))
        prior = prior[None,:,:]*(.24+.76*np.minimum(start[:,:,:1],1.25))
        scale = prior.reshape(g,-1)
        corr = np.exp(-.5*((logd[::2,None]-logd[None,::2])/1.25)**2)
        precision = np.kron(np.linalg.inv(corr+.05*np.eye(5)),np.eye(k))
        penalty = precision[None]/scale[:,:,None]/scale[:,None,:]
        for it in range(16):
            step = params@basis.T
            prob,jac = hist(step,partial,basis,optics,mix)
            prob = prob.reshape(g,-1)
            dev = -np.sum(total*freq*np.log(np.maximum(prob,1e-18)),axis=1)
            residual = (params-start).reshape(g,-1)
            reg = (penalty@residual[...,None])[...,0]
            dev += .5*(residual*reg).sum(1)
            good = dev < best
            stored[good] = params[good]
            best[good] = dev[good]
            w = total/np.maximum(prob, .002 if it<3 else 1e-5)
            jt = (jac * w[...,None]).swapaxes(1,2)
            hess = jt @ jac
            grad = (jt @ (freq-prob)[...,None])[...,0] - reg
            diag = np.arange(penalty.shape[1])
            hess[:,diag,diag] += hess[:,diag,diag]*(.04 if it<3 else .001)
            delta = np.linalg.solve(hess+penalty,grad[...,None]).reshape(params.shape)
            params += delta / np.maximum(1.,np.max(abs(delta),axis=(1,2),keepdims=True)/.45)
        # Fit constrained Hill curves after deblurring. Share the gate estimate
        # as a weak prior where the dose series does not resolve saturation.
        raw = (stored@basis.T).transpose(0,2,1)
        anchor = np.stack((np.log(peak[np.arange(g),pick]),shifts.ravel()[pick],slopes.ravel()[pick]),1)
        fit = np.tile(anchor[:,None],(1,n,1))
        invvar = 1/(.018+.009*np.abs(raw))**2
        ridge = 1/np.square([.22,.28,.25])
        for _ in range(10):
            a,m,h = fit.transpose(2,0,1)[:,:,:,None]
            z = np.exp(h)*(logd[::2]-m)
            f = expit(z)
            y = np.exp(a)*f
            jac = np.stack((y,-np.exp(h)*y*(1-f),z*y*(1-f)),axis=3)
            jt = (jac*invvar[...,None]).swapaxes(2,3)
            rhs = (jt@(raw-y)[...,None])[...,0]-ridge*(fit-anchor[:,None])
            inc = np.linalg.solve(jt@jac+np.diag(ridge),rhs[...,None])[...,0]
            fit += inc/np.maximum(1.,np.max(abs(inc),axis=2,keepdims=True)/.35)
        a,m,h = fit.transpose(2,0,1)[:,:,:,None]
        step = (np.exp(a)*expit(np.exp(h)*(logd-m))).transpose(0,2,1)
        return np.take_along_axis(project(step,score),order.argsort(axis=1)[:,None],axis=2)
