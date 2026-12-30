import sys
sys.path[:0]=['/workspace','/tests']
import inference as inf,synth_regimes as gen,numpy as np
for r,i in [(1,3000002),(5,1),(5,2000002)]:
    c,gt=gen.generate_study(r,i)
    tr=inf.flow.fit(c)
    Q=inf.response(c)@(tr.path>0).astype(float)
    Q/=np.linalg.norm(Q,axis=0)
    print(np.round((Q.T@Q)[-8:,-8:],2))
