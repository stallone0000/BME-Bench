# Modified 2026-12-30, GPL-3.0. Deterministic distance calibration.
import numpy as np
from scipy.special import expit, ndtr
from .geometry import Geometry


def response(params, logd, basis):
    a, m, h = (params @ basis.T).transpose(1,0,2)
    slope = np.exp(h[:,None])
    z = slope*(logd[None,:,None]-m[:,None])
    frac = expit(z)
    step = np.exp(a[:,None])*frac
    deriv = step*(1-frac)
    return step, np.stack([step,-slope*deriv,z*deriv],axis=2)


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
        center = np.zeros((3,k))
        center[:,0] = [np.log(1.7),0.,np.log(1.5)]
        prior = np.tile([.32,.16,.085,.054,.033,.018,.010],(3,1))
        prior[:,0] = [.27,.52,.36]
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
        params[:,:,0] = np.stack([np.log(peak[np.arange(g),pick]),shifts.ravel()[pick],slopes.ravel()[pick]],1)
        best = np.full(g,np.inf)
        stored = params.copy()
        damping = np.full((g,1),.03)
        # Continue from broad phenotype shifts to local variation.
        for it in range(24):
            if it in (0,6):
                active = prior.copy()
                if it == 0:
                    active[:,3:] *= .035
                penalty = 1/active.ravel()**2
                best.fill(np.inf)
                params = stored.copy()
            step, partial = response(params,logd[::2],basis)
            prob,jac = hist(step,partial,basis,optics,mix)
            prob = prob.reshape(g,-1)
            dev = -np.sum(total*freq*np.log(np.maximum(prob,1e-18)),axis=1)
            dev += .5*np.sum(((params-center)/active)**2,axis=(1,2))
            good = dev <= best
            stored[good] = params[good]
            if it >= 2:
                damping = np.clip(damping*np.where(good[:,None],.45,5.),.0001,10.)
            best[good] = dev[good]
            w = total/np.maximum(prob, .002 if it<3 else 1e-5)
            jt = (jac * w[...,None]).swapaxes(1,2)
            hess = jt @ jac
            grad = (jt @ (freq-prob)[...,None])[...,0] - penalty*(params-center).reshape(g,-1)
            diag = np.arange(len(penalty))
            hess[:,diag,diag] += penalty + hess[:,diag,diag]*damping
            delta = np.linalg.solve(hess,grad[...,None]).reshape(params.shape)
            params[~good] = stored[~good]
            delta[~good] = 0.
            params += delta / np.maximum(1.,np.max(abs(delta),axis=(1,2),keepdims=True)/.45)
        step,_ = response(stored,logd,basis)
        return np.take_along_axis(project(step,score),order.argsort(axis=1)[:,None],axis=2)
