import sys, types, numpy as np
sys.path.insert(0, '/t'); sys.path.insert(0, '/workspace')
import gen, score, panel
d = gen.batch(5)[:60]
for f, r, tr in d:
    o, iv, ev = panel.run(types.SimpleNamespace(**r))
    c = score.contributions(r, tr, o, iv, ev)
    T,N=r['valid'].shape
    D=tr['D']; err=np.abs(o-(1-D))
    print(T,N, round(np.sqrt(c[0]/c[1]),3), round(np.sqrt(c[2]/c[3]),3), 'mean|o-truth| side0', round(err[...,0].mean(),3),'side1', round(err[...,1].mean(),3), 'iv mean', round(iv.mean(),3), 'true chg', round(tr['chg'].mean(),3))
