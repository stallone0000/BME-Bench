import sys
sys.path[:0]=['/workspace','/tests']
import hidden_phantoms as hp, steering as st, pipeline, numpy as np
for seed in [2435496864,3916638365]:
 vals=[]
 for j in range(6):
    s,truth=hp.generate_preparation(11,j,seed)
    model=pipeline.run(s)
    score=hp.score_preparation(s,truth,model)
    vals.append([score['threshold'],(score['miss']+2*score['false'])/3,(2*score['miss']+score['false'])/3])
 print(seed,np.mean(vals,axis=0))
