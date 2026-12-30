import json,sys,numpy as np
from pathlib import Path
def get(name):
    log=Path('logs/'+name+'.log').read_text()
    data=json.JSONDecoder().raw_decode(log[log.index('{'):])[0]
    cases=data['cases']
    mat=np.array([list(c['errors'].values()) for c in cases if 'errors' in c])
    return data,mat,float(log.split('peak_bytes ')[1].split()[0])/2**20,log.strip().split()[-1]
if __name__=='__main__':
    for name in sys.argv[1:]:
        d,x,mem,r=get(name)
        print(name,d['counts'],mem,r,d['cases'][-1])
        print([(c['name'],c.get('error',c.get('failed'))) for c in d['cases'][:-7] if not c['pass']])
        if x.size:
            print(x.mean(0),x.max(0),x.argmax(0))
