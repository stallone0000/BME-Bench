"""Independent invariant and sensitivity checks on each full panel."""
from collections import Counter
import numpy as np
from workloads import (BASE_SEED, NOMINAL, REGIME_ORDER, generate_subject, x_to_eta,
                       check_eta_bounds, _footprint)
from utils.plant import render
from utils.calibration import course, pads, mix
from run_verifier import SUBJECTS_PER_REGIME


def verify(root):
    maxima = Counter()
    perms = Counter()
    outages = Counter()
    for regime in REGIME_ORDER:
        for sid in range(SUBJECTS_PER_REGIME):
            h = np.zeros(4)
            hist = []
            for v in generate_subject(regime, sid, root)['visits']:
                u, y, jitter = v['u'], v['y'], v['jitter']
                for phase in (v['phase'],v['phase_q']):
                    bpm = np.diff(phase)*500*60/(2*np.pi)
                    assert np.all(phase[:,100]==0) and bpm.min() >= 45 and bpm.max() <= 105
                assert (v['phase_q'][::-1]==v['phase_q']).all()
                assert np.max(abs(u))<=1 and abs(u.sum())<1.e-12 and len(np.unique(u))==10 and sum(u>0)==5
                assert np.max(abs(jitter))<=.08 and abs(jitter.sum())<1.e-12 and abs(jitter@u)<1.e-12
                assert .22 <= v['p_true'] <= .72 and abs(v['p_true']-v['dial'])<=.115
                assert np.min(v['duration'])>=1.4 and np.max(v['duration'])<=9 and np.max(abs(v['stress']))<=1.8
                assert .09 <= v['flex'] <= .32 and abs(v['slide']) <= .39
                assert np.max(abs(np.log(v['gain']))) <= .42 and np.max(abs(np.log(v['tau']/NOMINAL))) <= .65
                observed = np.isfinite(y).all(-1)
                assert np.array_equal(~observed,np.isnan(y).all(-1))
                assert np.array_equal(np.where(~observed.any(0))[0],v['outage_channels'])
                perms[v['perm_idx']] += 1
                if v['epoch']:
                    assert len(v['outage_channels']) in (2,3)
                    outages[len(v['outage_channels'])] += 1
                else:
                    assert v['slide']==0 and v['perm_idx']==0
                    a,b,c = np.split(v['rest'][80:],3)
                    assert np.max(abs(a))<=.22 and np.max(abs(b))<=.28 and np.max(abs(c-1))<=.11
                for sign in (u<0,u>0):
                    assert min(observed[sign,:6].sum(0))>=3
                    if not v['epoch']:
                        assert min(observed[sign].sum(0))>=4
                arr = np.column_stack((v['duration'],v['stress']))
                hist.extend(arr)
                x = np.r_[v['rest'],np.log(v['gain']),np.log(v['tau']/NOMINAL),np.zeros(8),v['slide'],v['flex'],v['p_true']]
                path,_,_ = course(x,v['load'],np.array(hist))
                for j,(dt,level) in enumerate(zip(v['duration'],v['stress'])):
                    h += -np.expm1(-dt/v['tau'])*(level*v['gain']-h)
                    assert np.max(abs(v['rest']+v['load']@h-path[j]))<1.e-12
                    assert not check_eta_bounds(x_to_eta(path[j],v['center'],v['width']))
                assert np.max(abs(h-v['terminal']))<1.e-12
                q = render(x_to_eta(path[-1],v['center'],v['width']),v['u_q'],v['phase_q'])
                assert np.max(abs(q-v['V_true']))<1.e-12 and np.max(abs(q))<=4.8
                row,lead = np.indices((10,6)).reshape(2,-1)
                m = mix(range(3), v['bias'])
                W,dW = pads(m,row,lead+6,v['belt'],x)
                pickup = _footprint(v['belt'],v['slide'],v['flex'])
                assert np.max(abs(W[:,2:]-pickup.reshape(-1,6)))<1.e-12
                assert np.max(abs(pickup.sum(-1)-1))<1.e-14 and np.min(pickup)>0
                if sid==0:
                    eps=1.e-6
                    def value(off):
                        return _footprint(v['belt'],v['slide']+off,v['flex']).reshape(-1,6)
                    assert np.max(abs((value(eps)-value(-eps))/(2*eps)-dW[:,2:]))<1.e-8
                    for k in range(4):
                        dx = np.eye(len(x))[99+k]*eps
                        def state(p):
                            return course(p,v['load'],np.array(hist))[0]
                        sensitivity = course(x,v['load'],np.array(hist))[2][:,k,None]*v['load'][:,k]
                        assert np.max(abs((state(x+dx)-state(x-dx))/(2*eps)-sensitivity))<1.e-8
                maxima['V'] = max(maxima['V'], float(np.max(abs(q))))
                maxima['visits'] += 1
    print(root, dict(maxima), 'limb permutations', dict(perms), 'outage counts', dict(outages))
    assert len(perms)==6 and len(outages)==2 and maxima['visits']==20*SUBJECTS_PER_REGIME


if __name__=='__main__':
    verify(BASE_SEED)
    verify(73149286)
