"""Additional low-background sensitivity experiment using synthetic tissue."""
import numpy as np
import dataset_gen as dg
from scan import scan
from glioma import PDE
from losses import Losses
from verify_suite import set_error

anatomy=dg.make_anatomy

def white_dominant(*args):
    phi,P=anatomy(*args)
    P=np.clip(.75+.65*(P-P[phi>=.5].mean()),.1,1.)
    return phi,P

def test():
    spec=list(dg.GROUP_SPECS[0])
    spec[8]=(.45,.65)
    spec[11]=(.02,.05)
    rng=np.random.default_rng(313741)
    errors=[]
    dg.make_anatomy=white_dominant
    try:
        for i in range(24):
            s=dg.generate_subject(rng,spec,i)
            d=scan(**s['obs'])
            p=PDE(d)
            th=Losses(d).infer(p)
            w=p.forecast(th)*d.phi
            v=s['truth']
            ref=v['theta']
            vis=[set_error((d.phi>=.5)&(w[1]>th[k]),(d.phi>=.5)&(v['w10']>ref[k])) for k in [5,6]]
            errors.append([abs(np.log(th[0]*ref[1]/(th[1]*ref[0]))),
                           np.linalg.norm(th[2:5]-ref[2:5]),
                           np.linalg.norm(w[0]-v['w08'])/np.linalg.norm(v['w08']),
                           np.mean(vis),set_error(w[2]>.01,v['w12']>.01)])
        print('24 low-background subjects, losses in contract order',np.mean(errors,0))
    finally:
        dg.make_anatomy=anatomy

if __name__=='__main__':
    test()
