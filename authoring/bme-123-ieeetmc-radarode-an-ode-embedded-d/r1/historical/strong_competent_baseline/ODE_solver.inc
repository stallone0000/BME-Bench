        import numpy as np
        c,delay,a,b=x
        s=np.clip((.7*a-b)/(.36*(.7*a+b)),-1,1)
        d=np.clip((delay-56+5*s)/12,-1,1)
        return np.column_stack((c-15+5*s-2*d,s,d))
