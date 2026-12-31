import numpy as np, sys
sys.path[:0]=['/workspace','/tests']
import hidden_phantoms as hp, steering as st, selectivity as se
def run(i,j,seed):
    s, truth = hp.generate_preparation(i,j,seed)
    bank, off=st.load_af(s['xyz'],s['lengths'],s['ve'])
    m,g,state=st.calibrate(bank,off,s)
    peak=st.drives(bank,off,m,g,s['pattern'])
    r,t=se.excitability(peak,s,state)
    score=hp.score_preparation(s,truth,dict(mix=m,gain=g,rho=r,tau=t))
    error=np.log(t/truth['tau'])
    width=s['width']
    b=state[-1]
    u=t[:,None,None]/(t[:,None,None]+width)
    v=u.mean(0);v-=v.mean(axis=1,keepdims=True)
    print(i,j,'T %.5f'%score['threshold'],'tau', np.round([np.median(t),t.min(),t.max(),np.std(np.log(t)),error.mean(),error.std(),np.log(r/truth['rho']).mean()],4), 'sweep',np.round([(b*v).sum()/(v*v).sum(),b.std(),(b*v).sum()/np.linalg.norm(v)/b.std()],3))
for seed,i,j in [(2435496864,11,k) for k in range(6)]+[(2435496864,10,0),(20260700,3,1),(20260700,1,0)]:
    run(i,j,seed)
