import numpy as np

def infer(p,evidence):
    o=np.full(p.alt.shape,.5)
    d=np.broadcast_to(p.switch[:,None],o.shape)
    e=np.zeros((*p.valid.shape,13))
    e[...,0]=1
    return o,d,e

def run(raw):
    return infer(raw,None)
