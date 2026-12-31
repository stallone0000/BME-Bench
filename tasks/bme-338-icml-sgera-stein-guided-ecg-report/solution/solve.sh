#!/bin/bash
set -eu
cd /workspace
sed -i '/^class Projector/,$d' utils_builder.py
cat >> utils_builder.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter1d

T = np.arange(-320,480,4,dtype=float)
MID = np.array([164,82,276,38,.26,.015])
UNIT = np.array([32,15,34,32,.13,.079])


def synchronize(data):
    valid = np.isfinite(data[...,0])
    signal = np.nan_to_num(data).astype(float)
    # Central chest leads give a stable trigger even for rotated frontal axes.
    chest = signal[:,:,4:].sum(2)
    band = gaussian_filter1d(chest[:,:,67:94],1.3)
    peak = np.argmax(band[:,:,4:-4],-1)+4
    left,mid,right = [np.take_along_axis(band,peak[...,None]+i,-1) for i in (-1,0,1)]
    delta = (peak[...,None]-13 + .5*(right-left)/np.maximum(2*mid-left-right,.001)).clip(-9,9)
    ix = np.arange(200) + delta
    lo = np.floor(ix).astype(int)
    fract = (ix-lo)[:,:,None,:]
    def pick(k):
        return np.take_along_axis(signal,(lo+k).clip(0,199)[:,:,None,:],-1)
    aligned = pick(0)*(1-fract)+pick(1)*fract
    base1 = aligned[...,2:11].mean(-1,keepdims=True)
    base2 = aligned[...,-15:-4].mean(-1,keepdims=True)
    aligned -= base1 + (base2-base1)*(T+296)/736
    # Robust location with a redescending weight across beats and leads.
    def combine(d,m):
        m = m[...,None]
        mean = (d*m).sum(1)/m.sum(1).clip(1)
        for scale in (.19,.09,.07):
            w = m/(1+((d-mean[:,None])/scale)**2)
            mean = (d*w).sum(1)/w.sum(1).clip(1e-6)
        return mean
    v = combine(aligned[:,:,5:].reshape(len(data),-1,200),valid[:,:,5:].reshape(len(data),-1))
    limb = [combine(aligned[:,:,j],valid[:,:,j]) for j in (0,1)]
    return v, np.stack(limb,1)


def bumps(p):
    pr,qs,rt,pv,qv,rv,sv,tv,st,tw,pw,b0,b1,b2,trigger = p.T[:,:,None]
    u = T-trigger
    def pulse(dt,w,amp):
        z = dt/w
        basis = np.exp(-.5*z*z)
        # Unit amplitude template, derivatives w.r.t. centre and width
        dc = amp*basis*z/w
        return basis, dc, dc*z
    P,dp,wp = pulse(u+pr,pw,pv)
    Q,dq,_ = pulse(u+.48*qs,.11*qs,qv)
    R,dr,_ = pulse(u,.14*qs,rv)
    S,ds,_ = pulse(u-.52*qs,.13*qs,sv)
    W,dt,wt = pulse(u-rt,tw,tv)
    rise = np.tanh((u-.88*qs)/9)
    fall = np.tanh((u-169)/20)
    F = .25*(1+rise)*(1-fall)
    up = st*F*(1-rise)/9
    down = st*F*(1+fall)/20
    # The ventricular widths and centres dilate together about R.
    dilation = u/qs*(dq+dr+ds) - .88*up
    delay = dp+dq+dr+ds+dt-up+down
    one = np.ones_like(u)
    clock = one*(T/400)
    pred = pv*P+qv*Q+rv*R+sv*S+tv*W+st*F+b0+b1*clock+b2*clock**2
    jac = np.stack([-dp,dilation,dt,P,Q,R,S,W,F,wt,wp,one,clock,clock**2,delay],1)
    return pred,jac


def fit(v, limb):
    # Find an initial duration from the two deflections flanking R.
    smooth = gaussian_filter1d(v,1.7,axis=1)
    q = 51 + smooth[:,51:75].argmin(1)
    s = 86 + smooth[:,86:101].argmin(1)
    qs = ((s-q)*4).clip(54,119)
    pr = -T[21 + gaussian_filter1d(v,3.6,axis=1)[:,21:58].argmax(1)]
    ti = 131 + np.abs(smooth[:,131:170]).argmax(1)
    tv = smooth[np.arange(len(ti)),ti]
    rt = np.where(abs(tv)<.08,276,T[ti])
    p = np.broadcast_to([164,82,276,.11,-.21,1.,-.26,.25,0.,52,26,0.,0.,0.,0.],(len(v),15)).copy()
    p[:,0],p[:,1],p[:,2],p[:,7] = pr,qs,rt,tv
    # Regularized robust simultaneous baseline and morphology fit.
    prior = np.array([164,82,276,.11,-.21,1.,-.26,.26,.015,51,26,0.,0.,0.,0.])
    scales = np.array([36,18,36,.03,.06,.17,.07,.15,.09,5,3,.08,.035,.08,2])
    reg = np.diag((.021/scales)**2)
    for it in range(7):
        pred,jac = bumps(p)
        resid = v-pred
        w = 1/(1+(resid/(.12 if it<2 else .048))**2)
        j = jac*w[:,None,:]
        grad = (j @ resid[...,None])[...,0] - (p-prior)@reg
        change = np.linalg.solve(j @ jac.transpose(0,2,1)+reg,grad[...,None])[...,0]
        p = prior + (p+change.clip(-scales,scales)-prior).clip(-2.7*scales,2.7*scales)
    # Regress the frontal R vector in the presence of Q/S overlap.
    u = (T[62:100]-p[:,14,None])/p[:,1,None]
    design = np.stack([np.exp(-.5*((u-c)/s)**2) for c,s in [(0,.14),(-.48,.11),(.52,.13)]]+[np.ones_like(u),u],2)
    a,b = (np.linalg.pinv(design) @ limb[:,:,62:100].transpose(0,2,1))[:,0,:].T
    angle = np.degrees(np.arctan2((2*b-a)/np.sqrt(3),a))
    physical = np.column_stack((p[:,:3],angle,p[:,7:9]))
    return ((physical-MID)/UNIT).clip(-3,3)


def posterior(x, report):
    ok = np.isfinite(report)
    # Account for weak or inverted T waves in the interval likelihood.
    sigma = np.array([.29,.28,.31,.28,.33,.34])+np.zeros_like(x)
    sigma[:,2] += .38*np.exp(-abs(.26+.13*x[:,4])/.07)
    offset = np.nanmean(report,0) - x.mean(0)
    for k in range(5):
        y = np.where(ok,report-offset,0.)
        d = (x[:,None]-y[None])/sigma[:,None]
        cost = np.sum(np.where(ok, 4*np.log1p(d*d/7)+np.log(sigma[:,None]),0.),2)
        # Marginalize omitted coordinates and discount common report patterns.
        cost -= (.45*y*y).sum(1)
        prob = np.exp(-cost.clip(-50,100)/(.63 if k==4 else .90))
        for _ in range(65):
            prob /= prob.sum(1,keepdims=True)
            prob /= prob.sum(0,keepdims=True)
        w = prob[:,:,None]*ok/(1+d*d/7)
        offset += (w*(y[None]-x[:,None])).sum((0,1))/w.sum((0,1)).clip(1)
    return prob, np.where(ok,report-offset,np.nan)


class Projector(Alignment):
    def forward(self, beats, reports):
        x = fit(*synchronize(beats))
        prob, y = posterior(x,reports)
        target = prob.T @ x
        # Pool paired evidence while retaining soft alternatives for close neighbours.
        correction = np.nan_to_num(y-target)
        y = target + .36*correction.clip(-.8,.8)
        x += (prob @ correction.clip(-.65,.65))*[.06,.04,.21,.06,.25,.30]
        # Adjust report projections using both alignment terms. Use the
        # posterior as soft labels, and row barycentres for paired geometry.
        with torch.enable_grad():
            a, weight, b = [torch.as_tensor(v,dtype=torch.float32) for v in (x,prob,y)]
            b = b.requires_grad_()
            init = b.detach().clone()
            for _ in range(2):
                logits = self.kernel.rbf_kernel(a,b)/.045
                pair = -(weight*(logits.log_softmax(1)+logits.log_softmax(0))).sum()/2
                left,right = [F.normalize(F.pad(v,(0,1),value=2.),dim=1) for v in (a,weight@b)]
                shape = self.distribution(left,-left,right,-right)
                obj = pair + 135*shape + 2*((b-init)**2).sum()
                grad, = torch.autograd.grad(obj,b)
                b = (b-.04*grad).detach().requires_grad_()
            y = b.detach().numpy()
        return x.clip(-3,3), y.clip(-3,3)
PY
