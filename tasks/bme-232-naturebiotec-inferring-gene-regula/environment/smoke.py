"""Tiny public interface check. Does not test numerical quality."""
import numpy as np
import torch
import transfer
import edges

def main():
    g = np.random.default_rng(7)
    normal = g.standard_normal
    d = 4
    case = dict(w=normal((64,d))*.2,b=normal(64)*.1,v=normal((16,64))*.12,
                c=normal(16)*.1,u=normal((1,16))*.2,h=np.zeros(1),
                direction=np.vstack([normal((2,d))*.1,np.zeros((62,d))]),
                precision=np.ones((64,d)),motif=np.eye(2),k=np.array(1),
                smooth=1.,tf=normal((2,3,2)),re=normal((2,3,2)),y=normal((2,3)),
                cov=np.tile(np.eye(3),(2,1,1)),burst=np.array(.1),
                load=np.eye(2),scatter=np.ones(2),epoch=0,source=0,state={},
                retain=np.full((2,2),.5),shift=np.zeros((2,3)),keep=np.ones(2),
                programs=np.stack([np.eye(d)]*3),drive=np.zeros((3,2,2)),bias=np.zeros((3,3)),
                alternate=np.full((2,2,2),.5),rho=np.zeros(2),scale=np.ones(2),
                tap_shift=np.zeros((2,3)),echo=np.zeros((2,3)),
                bridge=np.eye(6),start=np.full(6,1/6),move=np.full((1,6,6),1/6),query=normal((4,d)))
    z = np.asarray(transfer.infer(case))
    assert z.shape==(d,) and np.isfinite(z).all()
    with torch.no_grad():
        values = np.asarray(edges.contributions(transfer.model(case,z),case['query']))
    assert values.shape==(4,d) and np.isfinite(values).all()
    print('Interface OK')

if __name__=='__main__':
    main()
