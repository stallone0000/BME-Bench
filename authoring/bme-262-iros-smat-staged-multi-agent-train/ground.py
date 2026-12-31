import sys
from pathlib import Path
a=Path(__file__).resolve().parent
env=a.parents[1]/'tasks'/a.name/'environment'
sys.path[:0]=[str(env),str(a/'upstream-repo')]
from hardware.exo_policy import SMATExoPolicy
from exo_policy import ExoPolicy
import numpy as np
ref=SMATExoPolicy(str(a/'upstream-repo/checkpoints/stage4_coadaptation/model.zip'))
fixed=ExoPolicy()
f=np.load(a/'upstream-repo/rl_train/reference_data/segmented.npz')
assert np.array_equal(np.loadtxt(env/'hips.txt'),np.stack([f['q_hip_flexion_'+s] for s in 'rl'],axis=1))
z=np.random.default_rng(2621).normal(size=(1000,4))*[.3,.3,2,2]
delta=max(abs(ref.step(*x)-fixed.step(*x)).max() for x in z)
print('reference stride exact, 1000 sequential outputs max abs error',float(delta))
assert delta < 1e-6
