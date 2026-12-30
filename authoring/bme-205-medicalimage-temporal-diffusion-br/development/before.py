
class Transport:
    """Work in slowness coordinates so shared paths are linear."""
    def __init__(self, c):
        self.c = c
        self.alpha, velocity, self.spread = c['cal']
        tree = c['tree']
        parent = c['parent']
        self.g = g = c['group'].max()+1
        lengths = np.linalg.norm(tree[1:,:3] - tree[parent,:3],axis=1)
        self.path = np.zeros((len(tree),g))
        for j,(i,b) in enumerate(zip(parent,c['group']),1):
            self.path[j] = self.path[i]
            self.path[j,b] += lengths[j-1]/(velocity*tree[j,3])
        self.p = np.r_[np.ones(g), .08, .115, 10.]
        self.prior = self.p.copy()
        self.low = np.r_[np.full(g,.5), -.03, .055, 5.]
        self.high = np.r_[np.full(g,2.5), .23, .21, 16.]
        self.limits = np.r_[np.full(g,.35), .04, .025, 2.]

    def params(self):
        return np.r_[1/self.p[:-3],self.p[-3:]]

    def signal(self, jacobian=False):
        a = self.alpha
        start, beta, gain = self.p[-3:]
        travel = self.path @ self.p[:-3]
        end = np.argmax(travel)
        m = travel[end]
        stretch = 1 + self.spread*travel/m
        u = self.c['time'][:,None] - start - travel
        rel = np.maximum(u,0)/(beta*stretch)
        val = gain*(np.maximum(u,0)/(a*beta*(1+self.spread)))**a * np.exp(a-rel)
        if not jacobian:
            return val
        ds = val*(rel-a)/np.maximum(u,1.e-9)
        dg = val*rel*self.spread/(stretch*m)
        J = np.empty((*val.shape,len(self.p)))
        J[:,:,:-3] = ((ds+dg)[:,:,None]*self.path
                       - (dg*travel/m)[:,:,None]*self.path[end])
        J[:,:,-3] = ds
        J[:,:,-2] = val*(rel-a)/beta
        J[:,:,-1] = val/gain
        return val,J

    def update(self, grad, hess, noise):
        # A weak flow prior regularizes poorly visualized terminal branches.
        lam = (noise/.34)**2
        reg = np.r_[np.full(self.g,lam), (noise/.055)**2, (noise/.028)**2, (noise/1.8)**2]
        hess.flat[::len(grad)+1] += reg
        grad += reg*(self.prior-self.p)
        step = np.linalg.solve(hess,grad)
        step /= max(1., np.max(np.abs(step)/self.limits))
        self.p = np.clip(self.p+step,self.low,self.high)


def fit(case):
    return Transport(case)
