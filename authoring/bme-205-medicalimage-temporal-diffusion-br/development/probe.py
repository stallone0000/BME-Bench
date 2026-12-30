import sys
sys.path[:0]=['/workspace','/tests']
import evaluate as ev, inference as inv, numpy as np
for seed in map(int,sys.argv[1:]):
    ev.gen.MASTER_SEED=seed
    scores=[]
    for j in range(5):
        case,truth,_=ev.gen.generate_study(1,j)
        out=inv.predict_sequence(case)
        scores.append(list(ev._compute_metrics(*out[3:],truth).values()))
    print(seed,np.mean(scores,axis=0),np.array(scores)[:,3],flush=True)
