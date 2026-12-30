"""Keep the winning clock, predictor and deferred state integration intact."""
import math
import torch
from original_sampler import integrate_ode as solve


def q(x):
    for ax in (2, 3):
        left, right = x.chunk(2, ax)
        x = torch.cat([left + right, left - right], ax)
    return x/2


def integrate_ode(probe, z0, mu, sigma, budget):
    z, b = q(z0), q(mu)
    pinned = probe.acquired
    line = probe.observed-z
    h = torch.zeros_like(mu)
    last = None
    clock = 0.

    def observe(t, a):
        nonlocal h, last, clock
        u = math.log(1.006/(1.006-t))
        width = u - clock
        decay = math.exp(-8*width)
        # Prediction under frozen forcing and correction under a linear ramp.
        predicted = h if last is None else decay*h+(1-decay)*last
        x = q(torch.where(pinned,z+t*line,a))
        v,s,d = probe(t,x,predicted)
        e = 2*d - s[:,:,None,None,None]
        new = e/(1+e)
        if last is not None:
            h = predicted+(1-(1-decay)/(8*width))*(new-last)
        clock, last = u,new
        # The pinned entries do not affect the free dynamics. Supply the
        # nominal flow on these dummy slots of the legacy state vector.
        nominal = b+(t*sigma.square()-(1-t))*(a-t*b)/((1-t)**2+(t*sigma)**2)
        return torch.where(pinned,nominal,q(v)),s,d

    m,y,_ = solve(observe,z,b,sigma,budget)
    decay = math.exp(-8*(math.log(1.006/.006)-clock))
    memory = decay*h+(1-decay)*last
    return q(torch.where(pinned,z+.9*line,m)),q(torch.where(pinned,probe.observed,y)),memory
