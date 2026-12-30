import sys, json
import numpy as np
from pathlib import Path
def rows(folder):
    results=json.loads((Path(folder)/'results.json').read_text())
    scores=np.array([x.get('errors',[np.nan]*6) for x in results['cases'][1:161]])
    from groups import regimes
    return np.stack([scores[mask].mean(0) for mask in regimes().values()])
if __name__=='__main__':
    np.set_printoptions(precision=3,suppress=True)
    x=np.stack([rows(f) for f in sys.argv[1:]])
    print(x[0]*[1,1,1,1000,1000,100])
    print('spread %',100*(x.max(0)/x.min(0)-1))
    print('pooled',x[:,-1,:])
