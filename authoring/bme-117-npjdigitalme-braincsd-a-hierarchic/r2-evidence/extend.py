p='solution/Connect_gen.py'
s=open(p).read()
s=s[:s.index('def route')] + '''def route(s, coef, uncertainty):
    lib, net = s['library'], s['network']
    mate = s['mate']
    chosen = []
    for i,g in enumerate(s['gate']):
        ix = np.flatnonzero(s['block']==i)
        c = s['link'][i]
        d = np.sqrt(1-c*c)
        var = uncertainty[:,ix].mean(1)
        v = (1-c*c)*var+c*c*var[mate]
        # Score both orientations on the dominant networks for each branch.
        costs = []
        x = coef[:,ix]
        for fraction in (g[net],1-g[net]):
            keep = np.flatnonzero(fraction>=.5)
            scale = np.sqrt(fraction[keep])
            C = lib[:,keep][:,:,keep]*np.outer(scale,scale)
            C += np.diag(1-fraction[keep]+v[keep])
            data = np.hstack([d[:,None]*x-sign*c[:,None]*x[mate] for sign in (1,-1)])[keep]
            white = np.linalg.solve(np.linalg.cholesky(C),np.broadcast_to(data,(len(C),*data.shape)))
            costs.append((white**2).sum(1).reshape(len(lib),2,-1).sum(2).T)
        cost = costs[0][:,:,None]+costs[1][:,None,:]
        cost[:,np.arange(len(lib)),np.arange(len(lib))] = np.inf
        flip,p,q = np.unravel_index(cost.argmin(),cost.shape)
        cov = np.zeros_like(lib[0])
        for k,f in zip((p,q),(g[net],1-g[net])):
            cov += np.sqrt(np.outer(f,f))*lib[k]
        R = np.diag(d)
        R[np.arange(len(d)),mate] = (1-2*flip)*c
        chosen.append(R@cov@R.T)
    return np.array(chosen)


''' + s[s.index('class Inversion'):]
s=s.replace('self.n = self.P*self.V + self.G*self.T','''self.R = int(s['region'].max())+1
        self.n = self.P*self.V + (self.G+self.R)*self.T''')
s=s.replace('        self.spin =','''        rho = s['storage']
        self.release = np.where(lag>0,(1-rho)*rho**np.maximum(lag-1,0),0.)
        self.region = s['region']
        self.up = np.argsort(s['drain'])
        self.area = (self.region+self.R*t[:,None]).ravel()
        ar = np.eye(self.T)-s['persist']*np.eye(self.T,k=-1)
        self.pressure = (ar.T@ar)/(1-s['persist']**2)
        self.spin =''')
s=s.replace('return x[:p].reshape(self.V,self.P), x[p:].reshape(self.G,self.T)','''q = p+self.G*self.T
        return x[:p].reshape(self.V,self.P), x[p:q].reshape(self.G,self.T), x[q:].reshape(self.R,self.T)''').replace('a,d = ','a,d,p = ')
s=s.replace("        weights = s['mix'].copy()", """        # Diverted contrast emerges in a different parcel on later frames.
        local = p.T[:,self.region]
        flow = np.tanh(local)
        self.alpha = s['diversion']+s['swing']*flow
        self.change = s['swing']*(1-flow**2)*src
        src = self.transport(src,self.alpha*src)+s['response']*local
        history = self.history(d).T[:,self.packet]
        atten = np.exp(-s['saturation']*history**2)
        weights = s['mix'].copy()""")
s=s.replace('csr_matrix((weights.ravel()', 'csr_matrix(((weights*atten[:,:,None]).ravel()')
s=s.replace("self.gradient = s['slope']", "self.gradient = atten*s['slope']")
s=s[:s.index("        self.sens =")] + """        mixed = (self.M@src.ravel()).reshape(src.shape)
        self.sens = s['sensitivity']-2*s['saturation']*history*mixed
        return mixed + self.H@a[:,self.L+1:].T + history*s['sensitivity']

    def transport(self,u,stored):
        return u-stored+self.release@stored[:,self.up]

""" + s[s.index('    def history'):]
s=s.replace('        return ((self.M@u.ravel()',"""        dp = p.T[:,self.region]
        u = self.transport(u,self.alpha*u+self.change*dp)+self.s['response']*dp
        return ((self.M@u.ravel()""")
s=s.replace("        a[:,:self.L+1] =","""        downstream = self.release.T@src[:,self.s['drain']]-src
        p[:] = self.area_sum(src*self.s['response']+downstream*self.change)
        src += self.alpha*downstream
        a[:,:self.L+1] =""")
s=s.replace('    def prepare(self,w,precision):', '''    def area_sum(self,y):
        return np.bincount(self.area,y.ravel()).reshape(self.T,self.R).T

    def prepare(self,w,precision):''')
s=s.replace('        gram = np.empty',"""        drain_w = (self.release**2).T@w2.T[:,self.s['drain']]
        pressure_w = self.area_sum(w2.T*(self.s['response']-self.change)**2+drain_w*self.change**2)
        system = np.broadcast_to(self.pressure,(self.R,self.T,self.T)).copy()
        system[:,np.arange(self.T),np.arange(self.T)] += pressure_w
        self.press_inv = np.linalg.inv(system)
        w2 = w2*(1-self.alpha.T)**2+drain_w.T*self.alpha.T**2
        w1 *= 1-self.alpha.T
        gram = np.empty""")
s=s.replace('        d[:] = d@self.smooth','        p[:] = p@self.pressure\n        d[:] = d@self.smooth')
s=s.replace('        d[:] = np.einsum',"""        p[:] = np.einsum('rij,rj->ri',self.press_inv,p)
        d[:] = np.einsum""")
s=s.replace('[(6,6),(4,6),(2.6,7),(1.8,8),(1.3,8),\n                    (1,9),(1,10),(1,12),(1,16)]','''[(9,8),(6,8),(4,10),(2.6,10),(1.8,12),(1.3,12),
                    (1,14),(1,16),(1,18),(1,22)]''').replace('if i < 6:', 'if i < 7:').replace('if i==4:', 'if i==5:')
open(p,'w').write(s)
