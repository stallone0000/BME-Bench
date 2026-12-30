import json,sys
import numpy as np
np.set_printoptions(precision=5)
for f in sys.argv[1:]:
 v=np.array([x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x and int(x['name'].split('/')[1])<6]).reshape(6,6,3,6)
 print(f.split('/')[-2])
 z=(v.mean(2)+v.max(2))/2
 print(z.max(1))
 print('tails')
 for p in [np.sort(z,axis=1)[:,-2:].mean(1),np.sort(z,axis=1)[:,-3:].mean(1), v.max(2).mean(1), np.mean(v,axis=1).max(1),.5*z.max(1)+.5*z.mean(1),.3*z.max(1)+.7*v.max(2).mean(1),v.max((1,2))]:print(p.max(0))
 print('map',v[...,4].max(2))
