import json,sys,clips
import numpy as np
np.set_printoptions(precision=6)
for seed,f in zip([82094513,11042062,276212036698492],sys.argv[1:]):
 v=np.array([x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x and int(x['name'].split('/')[1])<6]).reshape(6,6,3,6)
 print(f.split('/')[-2])
 for k,b in np.ndindex(6,6):
  B,L,R=[g for _,_,g,_ in clips.cycle(seed,k,b)]
  v[k,b,2,4] *= np.sqrt(np.mean((B-L)[B>0]**2))/12
 z=(v.mean(2)+v.max(2))/2
 print(v.mean((0,1,2)))
 print(z.max((0,1)))
 print((.5*z.max(1)+.5*z.mean(1)).max(0))
 print((.5*v.max((1,2))+.5*v.mean((1,2))).max(0))
 print((.5*v.max((1,2))+.5*v.max(2).mean(1)).max(0))
