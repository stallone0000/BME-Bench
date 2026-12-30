import numpy as np,sys
sys.path[:0]=['/workspace','/tests']
import inference as inf, synth_regimes as gen, run_verifier as ev
for r,i in [(1,3000002),(5,1),(5,2000002),(7,2),(3,3),(3,4)]:
    c,gt=gen.generate_study(r,i)
    out=inf.predict_sequence(c)
    P=inf.response(c)
    print(r,i, 'signal mass',np.round(np.array(P.sum(axis=0)).ravel()[-40:].reshape(8,5).sum(axis=1),1))
    print('q',gt['q'].round(3),out[0].round(3))
    print('du',np.round(np.linalg.norm((out[-1]-gt['U'])[:,~np.isin(np.arange(len(c['tree'])),c['parent'])],axis=0),3))
    print('metrics',np.round(list(ev._compute_metrics(c,*out[3:],gt).values()),5))
