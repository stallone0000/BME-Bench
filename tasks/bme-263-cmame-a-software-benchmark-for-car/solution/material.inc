    def response(self, p, fraction, dt):
        return self.evaluate(p, fraction, dt, False)[0]

    def setup(self):
        self.xx = self.C[...,0,0]
        self.yy = self.C[...,1,1]
        self.xy = self.C[...,0,1]
        ic = self.Ic[...,None]
        inv = np.linalg.inv(self.C)[...,[0,1,0],[0,1,1]]
        self.iso = (.059*np.exp(8.023*(self.Ic_bar-3))/self.IIIc**(1/3))[...,None]*(
            np.array([1,1,0])-ic*inv/3)
        self.rate = self.Edot[...,[0,1,0],[0,1,1]]

    @staticmethod
    def stretch(x, a, b):
        # First and second invariant derivatives, including the soft compression switch.
        g = 1/(1+np.exp(-100*x))
        gp = 100*g*(1-g)
        e = np.exp(b*x*x)
        q = 2*x*e
        stress = a*(g*q+gp*(e-1)/b)
        tangent = a*(2*g*e*(1+2*b*x*x)+2*gp*q+100*gp*(1-2*g)*(e-1)/b)
        return stress, tangent

    def transient(self, delay, dt):
        t = np.arange(1,self.C.shape[1]+1)*dt
        shift = delay[None] + np.array([0.,.005,-.005])[:,None,None]
        u = t[:,None,None,None] - shift*.001
        curve = .25*(1+np.tanh((u-.16)/.012))*(1-np.tanh((u-.484)/.012))
        model = activestress_activation(dict(alpha_min=-30., alpha_max=5.,sigma0=1.),None)
        tau = np.empty_like(curve)
        prev = 0.
        for i,c in enumerate(curve):
            model.act_curve = c
            prev = tau[i] = model.tau_act(prev,dt)
        return tau[:,0].transpose(2,1,0), ((tau[:,1]-tau[:,2])*100).transpose(2,1,0)

    def evaluate(self,p,fraction,dt,jac=True):
        if not hasattr(self,'iso'):
            self.setup()
        T,Td = self.transient(p[:,6:8],dt)
        out = p[:,8,None,None]*self.rate
        D = None
        if jac:
            D = np.empty((len(p),9,*out.shape[1:]))
            D[:,8] = self.rate
        for j,w in enumerate((fraction,1-fraction)):
            theta = np.deg2rad(p[:,j,None])
            c,s = np.cos(theta),np.sin(theta)
            u,v,h = c*c,s*s,c*s
            ff = np.stack((u,v,h),-1)
            ee = np.stack((v,u,-h),-1)
            fe = np.stack((-2*h,2*h,u-v),-1)
            a = u*self.xx+v*self.yy+2*h*self.xy
            b = v*self.xx+u*self.yy-2*h*self.xy
            z = h*(self.yy-self.xx)+(u-v)*self.xy
            x,xp = self.stretch(a-1,18.472,16.026)
            y,yp = self.stretch(b-1,2.481,11.12)
            mix = .216*np.exp(11.436*z*z)
            r = mix*z
            rp = mix*(1+22.872*z*z)
            w = w[:,None,None]
            K = p[:,2+j,None,None]
            A = p[:,4+j,None,None]
            passive = w*(self.iso+x[...,None]*ff+y[...,None]*ee+r[...,None]*fe)
            active = w*T[j,...,None]
            out += K*passive+A*active*ff
            if jac:
                dp = ((2*z*xp-2*r)[...,None]*ff+(2*r-2*z*yp)[...,None]*ee+
                      (x-y+rp*(b-a))[...,None]*fe)
                D[:,j] = (np.pi/180)*(w*K*dp + A*active*fe)
                D[:,j+2] = passive
                D[:,j+4] = active*ff
                D[:,j+6] = w*A*Td[j,...,None]*ff
        return out,D
