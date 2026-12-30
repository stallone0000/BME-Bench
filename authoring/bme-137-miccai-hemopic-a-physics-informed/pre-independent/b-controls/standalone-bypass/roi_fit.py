import numpy as np
from preprocessing import normalize

def solve(data):
    # Independent steady-flow surrogate. No pipeline hooks.
    a=normalize(data)
    f,v,d,s=data["prior"].transpose(2,0,1)
    return dict(arterial=a/a.max(1,keepdims=True),
                maps=np.stack([f,v,60*v/f],axis=-1))

if __name__=='__main__':
    import sys
    with np.load(sys.argv[1]) as data:
        np.savez(sys.argv[2],**solve(data))
