import sys
import numpy as np
from hidden_gen import generate_hidden_cohort, trilinear_shift, make_xyz, validate_subject, scanner_blur, replay_pde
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
err = max(abs(translate(vol,d)-trilinear_shift(vol,d)).max()
          for d in rng.uniform(-.8,.8,(20,3)))
assert err < 1e-13
print('shift error',err)
from losses import Fit
for seed in map(int,sys.argv[1:]):
    cohort = generate_hidden_cohort(seed)
    assert len(cohort)==288
    stats = []
    for s in cohort:
        ok,reason = validate_subject(s)
        assert ok, reason
        tissue = s.phi>=.5
        stats.append([tissue.mean(),s.P[tissue].mean(),s.P[tissue].std(),s.valid.mean(),s.sigma])
    central = np.mean([.48<=v[1]<=.74 for v in stats])
    assert central>=.75
    print(seed,'central fraction',central,'support meanP stdP valid sigma',np.min(stats,0),np.max(stats,0))
    s = cohort[0]
    d = scan(s.phi,s.P,s.flair,s.core,s.pet,s.valid,s.sigma)
    pde = PDE(d)
    np.testing.assert_allclose(pde.forecast(s.theta_true),replay_pde(s.phi,s.P,s.theta_true),atol=1e-14,rtol=0)
    x = np.r_[s.theta_true,1.,.09,.45,.23,-.3,.17,.08,.09,-.03,4.]
    fit = Fit(d,pde,x)
    fit.weight = 1.
    w = fit.density(x)
    np.testing.assert_allclose(fit.signal(w,x),scanner_blur(w*(1-.45*w**3),d.sigma),atol=1e-14,rtol=0)
    r,J = fit.residual(x,True)
    errors = []
    for k in range(len(x)):
        dx = np.zeros_like(x)
        dx[k] = 1e-6
        num = (fit.residual(x+dx,False)-fit.residual(x-dx,False))/2e-6
        errors.append(np.linalg.norm(num-J[:,k])/np.linalg.norm(num))
    print('max relative Jacobian column error',max(errors))
    assert max(errors)<.002
