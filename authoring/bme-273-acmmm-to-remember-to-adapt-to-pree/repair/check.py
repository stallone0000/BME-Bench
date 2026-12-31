import numpy as np
from phantom import generate_stream, REGIME_SPECS
from utils.util import observations, _noise_variance
for j,spec in enumerate(REGIME_SPECS):
    rng = np.random.default_rng(741900+j*1009)
    scores = []
    diff = []
    for i in range(16):
        pairs = generate_stream(rng,spec)
        memory = {}
        for t,(pr,sid) in enumerate(zip(pairs,spec["schedule"])):
            x=pr["X_cal"].reshape(300,30)
            fp=np.log(_noise_variance(x.T@x/len(x)))
            for idx,record in enumerate(memory.get('bank',[])):
                w=x/record['scale']
                q=record['basis']
                mse=np.mean((w-w@q@q.T)**2)
                d=np.mean(abs(fp-record['log_var']))
                score=d+.55*max(mse-.95,0)
                if idx==sid:
                    scores.append((score,d,mse,i,t))
                else:
                    diff.append((score,d,mse,i,t))
            obs=observations(pr["X_cal"],memory)
            if obs[0] is not memory["bank"][sid]['spectra']:
                print('mismatch',j+1,i,t, np.round(scores[-1],4))
                break
    print(j+1,'max same',np.round(max(scores),4),'min diff',np.round(min(diff),4) if diff else '')
