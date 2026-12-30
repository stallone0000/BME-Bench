import torch


def integrate_ode(probe,z0,mu,sigma,budget):
    # Integrate only the nominal Gaussian part, sample risk along that path.
    def path(t):
        return t*mu+((1-t)**2+(t*sigma)**2).sqrt()*z0
    cost = torch.zeros_like(mu)
    for i in range(budget):
        t = (i+.5)/budget
        cost += probe(t,path(t))[2]/budget
    return path(.9),path(1.),cost
