        import numpy as np
        (u,f),(v,g)=x
        s=((.7*f-g)/np.maximum(.7*f+g,.2)/.36).clip(-1,1)
        D=np.diff(np.eye(len(s)),n=2,axis=0)
        s=np.linalg.solve(np.eye(len(s))+.08*D.T@D,s).clip(-1,1)
        d=((v-u-56+5*s)/12).clip(-1,1)
        d=np.linalg.solve(np.eye(len(d))+.02*D.T@D,d).clip(-1,1)
        return np.stack([u-15+5*s-2*d,s,d],axis=1)
