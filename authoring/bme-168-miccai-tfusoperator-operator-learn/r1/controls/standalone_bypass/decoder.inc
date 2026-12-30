    def carriers(self, case, raw):
        import numpy as np
        grid=np.indices((12,)*3).reshape(3,-1).T-5.5
        dist=grid@case['axis'].T
        # Analytic plate transmission based on the partial-volume CT integral.
        thickness=case['ct'].mean((1,2,3))*12.
        loss=np.exp(-.13*thickness*case['hz'][:,None]/4.e5)
        env=case['ff'].reshape(3,16,-1).transpose(0,2,1)*loss[:,None]
        return env*np.exp(2j*np.pi*case['hz'][:,None,None]*dist/1.5e6)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        w=np.exp(case['hz'][:,None]*1e-6*(2j*np.pi*delay+log_tx/.4))
        p=np.einsum('bvi,bqi,bi->bqv',kernel,case['drive'],w,optimize=True)
        return abs(p).reshape(3,-1,12,12,12)
