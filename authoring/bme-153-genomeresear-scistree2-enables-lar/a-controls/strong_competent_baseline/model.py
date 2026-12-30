import numpy as np


class Monitor:
    """Joint discrete filtering with a plug-in estimate for each liquid state."""
    def __init__(self, G):
        self.G = G
        self.n = G.shape[1]

    def design(self, capacity, error, depth):
        centered = self.G - self.G.mean(1,keepdims=True)
        C = centered@centered.T/self.n
        noise = (.04+error)*5000/depth
        chosen = []
        for _ in range(capacity):
            gain = np.einsum('ij,ij->i',C,C)/(C.diagonal()+noise)
            gain[chosen] = -1
            j = int(gain.argmax())
            C -= np.outer(C[j],C[j])/(C[j,j]+noise[j])
            chosen.append(j)
        self.P = self.G[chosen]
        self.e, self.d = error[chosen], depth[chosen]
        return chosen

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.left = 12
            self.stock = np.full(len(self.P),3)
            self.x = self.z = self.u = self.P.mean(1)
            self.w = np.full((self.n,self.n),1/self.n**2)
        # Independent Markov changes with full joint prior including both-redraw events.
        q = (1-switch)*self.w + switch*self.w.mean(0,keepdims=True)
        self.prior = .70*q + .30*q.mean(1,keepdims=True)
        self.step = renewal*(1-lag)
        self.r = renewal
        self.z0 = lag*self.z+(1-lag)*(1-renewal)*self.x
        self.scale = (.5-self.e)*purity
        self.a = np.repeat([.56,.24],4)
        wa,wb = self.prior.sum(1),self.prior.sum(0)
        mu,nu = self.P@wa,self.P@wb
        centered = self.P-mu[:,None]
        C = (centered*wa)@centered.T
        forced = self.stock == self.left
        use = []
        for a in self.a:
            p = self.e+self.scale*(a*(self.z0+self.step*mu)+(1-a)*(.22*self.u+.78*nu))
            noise = p*(1-p)/(self.d*(self.scale*a*self.step)**2)+.01
            gain = self.stock**.8*np.einsum('ij,ij->i',C,C)/(C.diagonal()+noise)
            gain += forced*(1+gain.max())
            gain[self.stock==0] = -1
            gain[use] = -1
            j = int(gain.argmax())
            use.append(j)
            C -= np.outer(C[j],C[j])/(C[j,j]+noise[j])
        self.j = np.array(use)
        self.stock[self.j] -= 1
        self.left -= 1
        return self.panel[self.j]

    def update(self, alt, total):
        j = self.j
        V = self.P[j]
        p = self.e[j]+self.scale[j]*(self.a*self.z0[j]+(1-self.a)*.22*self.u[j])
        da = self.scale[j]*self.a*self.step
        db = self.scale[j]*(1-self.a)*.78
        def ell(q):
            return alt*np.log(q)+(total-alt)*np.log1p(-q)
        la, lb = ell(p+da)-ell(p), ell(p+db)-ell(p)
        cross = ell(p+da+db)-ell(p)-la-lb
        loglike = (la@V)[:,None]+(lb@V)[None,:]+(V.T*cross)@V
        post = self.prior*np.exp(loglike-loglike.max())
        self.w = post/post.sum()
        wa, wb = self.w.sum(1),self.w.sum(0)
        self.x = (1-self.r)*self.x+self.r*(self.P@wa)
        self.z = self.z0+self.step*(self.P@wa)
        self.u = .22*self.u+.78*(self.P@wb)
        return wa
