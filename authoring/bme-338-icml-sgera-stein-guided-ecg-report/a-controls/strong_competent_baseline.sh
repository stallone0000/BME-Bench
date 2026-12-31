#!/bin/bash
set -eu
cd /workspace
sed -i '/^class Projector/,$d' utils_builder.py
cat >> utils_builder.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax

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


from scipy.optimize import linear_sum_assignment

def bank(v,lo,hi,grid,make):
    mask = (T>=lo)&(T<=hi)
    t = T[mask]
    y = v[:,mask]
    basis = np.stack(make(t,grid[:,None])+[np.ones((len(grid),len(t))), np.broadcast_to((t-t.mean())/100,(len(grid),len(t)))],axis=2)
    coeff = np.linalg.pinv(basis) @ y.T
    error = np.mean((basis@coeff-y.T)**2,axis=1)
    choice = np.argmin(error,axis=0)
    return grid[choice],coeff[choice,:,np.arange(len(y))]


def fit(v,limbs):
    def pulse(t,c,w):
        return np.exp(-.5*((t-c)/w)**2)
    pr,_ = bank(v,-308,-62,np.arange(98,233,2),
                lambda t,k:[pulse(t,-k,26)])
    qs,_ = bank(v,-75,75,np.arange(54,120,1),
                lambda t,k:[pulse(t,0,.135*k),pulse(t,-.48*k,.11*k),pulse(t,.52*k,.13*k)])
    # Joint ST plateau and repolarization with trend and variable duration
    grid = np.arange(205,353,2)
    rt,coef = bank(v,100,455,grid,
                   lambda t,k:[pulse(t,k,51),np.broadcast_to(.5*(1-np.tanh((t-169)/20)),(len(k),len(t)))])
    rt = np.where(abs(coef[:,0])<.055,276,rt)
    u = T[62:100]/qs[:,None]
    design = np.stack([pulse(u,0,.14),pulse(u,-.48,.11),pulse(u,.52,.13),np.ones_like(u),u],2)
    a,b = (np.linalg.pinv(design) @ limbs[:,:,62:100].transpose(0,2,1))[:,0,:].T
    angle = np.degrees(np.arctan2((2*b-a)/np.sqrt(3),a))
    return ((np.column_stack((pr,qs,rt,angle,coef[:,:2]))-MID)/UNIT).clip(-3,3)


class Projector(Alignment):
    def forward(self,beats,reports):
        x = fit(*synchronize(beats))
        offset = np.nanmean(reports,axis=0)-x.mean(0)
        scale = np.array([.30,.29,.35,.29,.34,.42])
        for _ in range(5):
            d = np.nan_to_num((reports[None]-offset-x[:,None])/scale)
            cost = (np.sqrt(1+(d/2)**2)-1).sum(2)*4
            prob = np.exp(-cost/.78)
            for i in range(80):
                prob /= prob.sum(1,keepdims=True)
                prob /= prob.sum(0,keepdims=True)
            offset += np.nansum(prob[...,None]*d.clip(-1.5,1.5),axis=(0,1))*scale/np.isfinite(reports).sum(0)
        match = linear_sum_assignment(cost.T)[1]
        target = .60*(prob.T@x)+.40*x[match]
        correction = np.nan_to_num(reports-offset-target).clip(-.7,.7)
        y = target + .4*correction
        x += (prob @ correction)*[.10,.05,.25,.05,.27,.38]
        return x.clip(-3,3),y.clip(-3,3)
PY
