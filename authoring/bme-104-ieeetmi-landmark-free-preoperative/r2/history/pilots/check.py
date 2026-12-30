from pathlib import Path
import numpy as np,sys,json
for label in sys.argv[1:]:
    a=json.loads((Path(__file__).parent/(label+'.json')).read_text())
    print(label,a['counts'],a.get('error'),a.get('worker_sec'))
    X=np.array([k['scores'] for k in a['cases'] if 'scores' in k])
    print(len(X))
    if len(X)==126:
        pat=X.reshape(18,7,6).mean(1)
        reg=pat.reshape(6,3,6).mean(1)
        print('reg',reg,'\nper epoch',X.reshape(18,7,6).mean(0))
        data=np.stack([pat.mean(0),reg.max(0),pat.max(0)])
        print('maxima',data,'\nsuggested',data.T/.805)
        lim=np.stack([np.array([q['limit'] for q in a['cases'] if q['family']==g and 'limit' in q]) for g in ('pooled','roll','roll/0')])
        print('headroom',100*(1-data/lim))
