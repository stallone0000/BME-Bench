"""Audit all current sensor realizations and latent envelopes in both suites."""
from pathlib import Path
import sys
import numpy as np
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(d/'tests'))
import verify as v
basis=v.GaitBasis(d/'environment/hips.txt')

def checked_smooth(t, knots):
    assert (np.diff([k[0] for k in knots])>0).all()
    return v._smooth_knots(t,knots)

for suite in [680241,45199712]:
    count=0
    for i in range(36):
        # Recreate both arms independently without reusing a mutated spec.
        spec=v.make_12_trial_specs()[i%12]
        spec.seed+=suite+(i//12)*103971
        rng=np.random.default_rng([spec.seed,314])
        spec.phi0+=rng.uniform(-np.pi,np.pi)
        spec.rho=tuple(np.clip(np.array(spec.rho)+rng.uniform(-.04,.04,2),.3,.7))
        spec.inertia=tuple(np.clip(np.array(spec.inertia)+rng.uniform(-.08,.08,2),1.3,2.3))
        data=v.build_trial_data(spec,basis)
        shape=(1300,2)
        q,w,slip,comp=(np.zeros(shape),np.zeros(shape),np.zeros(shape),np.ones(shape))
        aux=v.modalities(spec,np.arange(1300)*v.DT,checked_smooth,q,w,slip,comp)
        h=aux['h']
        assert (h==data['h']).all() and (h[:300]==1).all() and h.min()>=.34 and h.max()<=1
        assert np.max(abs(q))<=.067 and np.max(abs(slip))<=.055 and np.max(abs(comp-1))<=.31
        assert np.max(abs(data['slip']-slip))<=.014+1e-12
        assert np.max(abs(data['comp']/comp/np.array(spec.comp0)-1))<=.40+1e-12
        assert np.all(q[:300]==0) and np.all(slip[:300]==0) and np.all(comp[:300]==1)
        assert all(np.isfinite(aux[k][:300]).all() for k in ['imu_err','emg_err'])
        assert all(np.isnan(aux[k][300:]).any() for k in ['imu_err','emg_err'])
        count+=1
    print(suite,count,'full trials with ordered transition times and valid envelopes')
