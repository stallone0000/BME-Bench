from water import *
from ode_functions_solver import derive,jacobian
from scipy.integrate import solve_ivp
truth=np.load('/src/tests/golden/data/paper_tonneau_2025.npz')
print(N,K.n_reactions,STATE,source(1.17,1.),np.where(PATHS)[1])
for rate in (1.,1000.,1e6):
    for pressure in (1.,5.):
        y=initial(13*pressure,7.)
        ph=7.
        for dt,r in [(30/rate,rate),(500-30/rate,0)]:
            z=solve_ivp(derive,(0,dt),y,args=(source(1.17,r),),method='Radau',jac=jacobian,rtol=1e-9,atol=1e-12)
            y=z.y[:,-1]
            ph=min(ph,6-np.log10(z.y[2].max()))
        i,j=list(truth['dose_rates']).index(rate),list(truth['po2']).index(pressure)
        target=[truth[k][i,j,-1] for k in ('o2_final','h2o2_final','ph_min')]
        print(rate,pressure,np.array(target),np.r_[y[:2],ph]-target)
