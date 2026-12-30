    def carriers(self, case, raw):
        import numpy as np
        grid=np.indices((12,)*3).reshape(3,-1).T-5.5
        dist=grid@case['axis'].T
        env=raw.numpy().reshape(3,16,-1).transpose(0,2,1).clip(0,1)
        return env*np.exp(2j*np.pi*case['hz'][:,None,None]*dist/1.5e6)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        w=np.exp(case['hz'][:,None]*1e-6*(2j*np.pi*delay+log_tx/.4))
        p=np.einsum('bvi,bqi,bi->bqv',kernel,case['drive'],w,optimize=True)
        return abs(p).reshape(3,-1,12,12,12)
