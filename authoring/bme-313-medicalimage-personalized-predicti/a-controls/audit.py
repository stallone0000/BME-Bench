import sys
import numpy as np
from dataset_gen import generate_cohort, trilinear_shift_zero, make_xyz
from losses import translate, tobit, Losses
from glioma import PDE
from scan import scan
from scipy.stats import norm

# Verify both likelihood tails, the uncensored term and derivatives.
noise = .012
meas = np.repeat([0.,.43,1.],9)
raw = meas + noise*np.tile([-16,-8,-3,-1,0,1,3,8,16],3)
mask = (meas==0)|(meas==1)
sign = 1-2*meas[mask]
def evaluate(raw):
    return tobit(raw,meas,mask,sign,noise,True)
r,j = evaluate(raw)
truth = np.r_[-2*norm.logcdf(-raw[:9]/noise), ((raw[9:18]-.43)/noise)**2,
              -2*norm.logsf((1-raw[18:])/noise)]
np.testing.assert_allclose(r*r, truth, rtol=1e-12)
h = 1.e-7
num = (evaluate(raw+h)[0]-evaluate(raw-h)[0])/(2*h)
np.testing.assert_allclose(num,j,rtol=1e-7,atol=1.e-7)
print('Tobit max abs error', abs(r*r-truth).max(),'Jacobian',abs(j-num).max())
rng = np.random.default_rng(8612)
vol = rng.normal(size=make_xyz().shape[:3])
err = max(abs(translate(vol,d)-trilinear_shift_zero(vol,d)).max()
          for d in rng.uniform(-.8,.8,(20,3)))
assert err < 1e-13
print('shift error',err)
for seed in map(int,sys.argv[1:]):
    cohort,_ = generate_cohort(seed=seed)
    stats = []
    for subject in cohort:
        obs,truth = subject['obs'],subject['truth']
        d = scan(**obs)
        tissue = d.phi>=.5
        stats.append([tissue.mean(),d.P[tissue].mean(),d.P[tissue].std(),d.valid.mean(),d.sigma])
        if seed==20260313 and subject['subject_id'].startswith(('G01_baseline_cortex_s15','G05_heavy_psf_blur_s06','G03_steep_void_high_p_s00')):
            pde = PDE(d)
            th = Losses(d).infer(pde)
            ref = truth['theta']
            est = pde.forecast(th)[2]*d.phi>.01
            goal = truth['w12']>.01
            print(subject['subject_id'],'D',th[0],ref[0],'SB',abs(np.log(th[0]*ref[1]/(th[1]*ref[0]))),'ORG',np.linalg.norm(th[2:5]-ref[2:5]),'INF',np.sum(est^goal)/(est.sum()+goal.sum()))
    print("central fraction",np.mean([(0.48<=v[1]<=0.74) for v in stats]))
    print(seed,'support meanP stdP valid sigma',np.min(stats,0),np.max(stats,0))
    vals = np.array(stats)
    assert np.all(vals.min(0)>=[.2,.30,.025,.70,.45])
    assert np.all(vals.max(0)<=[.65,.82,.32,1.,1.05])
    assert np.mean((vals[:,1]>=.48)&(vals[:,1]<=.74))>=.75
