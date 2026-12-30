import json,sys
import numpy as np
def read(path):
    d=json.load(open(path))
    x=np.array([list(c['metrics'].values()) for c in d['cases'] if 'metrics' in c][:24])
    return np.vstack([x.mean(0), x.reshape(4,6,5).max(1)])
if __name__=='__main__':
    for path in sys.argv[1:]:
        print(path,read(path)*1000,sep='\n')
