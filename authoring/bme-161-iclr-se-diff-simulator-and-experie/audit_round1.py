"""Private physical and data separation checks, no candidate code imported."""
import numpy as np
from itertools import permutations
from utils import plant
import workloads as w

def state(d,eta):
    c,r,width,a,b = eta
    return np.concatenate([(a*width**2/7.5).ravel(), (b*width**2/7.5).ravel(),
                           (c-d['center'])/d['width'], r/d['width'], width/d['width']])

def audit(seed):
    w.BASE_SEED=seed
    cases=0
    reconnects=0
    counts=set()
    seen=set()
    changes=[]
    for r in range(4):
        for s in range(w.SUBJECTS_PER_REGIME):
            stream=w.generate_subject(r,s)
            before=None
            for visit,packet in enumerate(stream):
                ctx=stream.gi_frame.f_locals
                order=tuple(ctx['order'])
                counts.add(order)
                d=packet['data']
                assert d['epoch']==visit
                assert set(d)==set('epoch y u phase sigma rho center width hp dial bias sd load'.split())
                assert not any(np.shares_memory(probe,arr) for probe in (packet['u_q'],packet['phase_q'],packet['T_q'],*packet['eta_true']) for arr in d.values() if isinstance(arr,np.ndarray))
                x=state(d,packet['eta_true'])
                assert np.max(abs(x-ctx['x'])) < 1e-13
                if visit:
                    reconnects+=int(order!=previous)
                    cov=d['load']@d['load'].T+np.diag(d['sd']**2)
                    changes.append((x-before) @ np.linalg.solve(cov,x-before))
                else:
                    assert order==(0,1,2)
                    assert abs(x[80:85]).max()<=.22 and abs(x[85:90]).max()<=.28
                    assert abs(x[90:]-1).max()<=.11
                before=x
                previous=order
                y=d['y']
                valid=np.isfinite(y[:,:,0])
                assert np.isfinite(y[valid]).all() and np.isnan(y[~valid]).all()
                assert (~valid.any(0)).sum() in ((2,3) if visit else (0,))
                for sign in (-1,1):
                    n=valid[sign*d['u']>0].sum(0)
                    assert n[:6].min()>=3 if visit else n.min()>=4
                assert np.all(np.abs(ctx['jitter'])<=.08)
                pole=ctx['pole']
                assert .22 <= pole <= .72 and abs(d['dial']-pole)<=.115
                terminals=np.array([np.zeros((10,300)),*ctx['source'][:,:2].transpose(1,0,2)])
                ra,la,ll=terminals[list(order)]
                I,II=la-ra,ll-ra
                limb=np.stack([I,II,II-I,-.5*(I+II),I-.5*II,II-.5*I],axis=1)
                chest=ctx['source'][:,2:] - d['bias'][:,0,None]*I[:,None] - d['bias'][:,1,None]*II[:,None]
                raw=np.concatenate([limb,chest],axis=1)
                lp=ctx['lp']
                assert np.max(abs(lp[:,:,1:]-pole*lp[:,:,:-1]-(1-pole)*raw[:,:,1:]))<1e-14
                assert np.all(lp[:,:,0]==0)
                assert packet['probe_seed'] not in seen
                seen.add(packet['probe_seed'])
                cases+=1
    assert cases==20*w.SUBJECTS_PER_REGIME and counts==set(permutations(range(3)))
    print(seed,cases,'visits',reconnects,'layout changes',len(counts),'layouts',np.mean(changes),'mean squared standardized innovation (95 coordinates)')
for seed in [8429137,308161]:
    audit(seed)
