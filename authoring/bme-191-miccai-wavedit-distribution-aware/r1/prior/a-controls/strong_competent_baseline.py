import math
import torch

def integrate_ode(probe,z0,mu,sigma,budget):
    # Remove known Gaussian motion, then RK4 on a compressed tail mesh.
    y = z0
    cost = torch.zeros_like(z0)
    tau = .005
    def rhs(u,y):
        dt = math.exp(-u)
        t = min(1.,max(0.,1+tau-dt))
        q = (1-t)**2+(t*sigma)**2
        r = q.sqrt()
        v,_,density = probe(t,t*mu+r*y)
        return dt*((v-mu)/r-y*(t*sigma.square()-(1-t))/q),dt*density
    for lo,hi,n in ((0.,.9,3),(.9,1.,5)):
        start = -math.log(1+tau-lo)
        h = (-math.log(1+tau-hi)-start)/n
        for i in range(n):
            u = start+i*h
            k1,a1 = rhs(u,y)
            k2,a2 = rhs(u+h/2,y+h*k1/2)
            k3,a3 = rhs(u+h/2,y+h*k2/2)
            k4,a4 = rhs(u+h,y+h*k3)
            y = y+h/6*(k1+2*k2+2*k3+k4)
            cost += h/6*(a1+2*a2+2*a3+a4)
        if hi == .9:
            mid = hi*mu+((1-hi)**2+(hi*sigma)**2).sqrt()*y
    return mid,mu+sigma*y,cost
