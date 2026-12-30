import json,sys
import numpy as np
np.set_printoptions(precision=5)
for f in sys.argv[1:]:
 v=np.array([x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x and int(x['name'].split('/')[1])<6]).reshape(6,6,3,6)
 print(f.split('/')[-2])
 for scale in [.2,.25,.333,.5,1.]:
  a=v[:,:,:,4]*[1,1,scale]
  z=(a.mean(2)+a.max(2))/2
  print(scale, a.mean(),z.max(),np.sort(z,1)[:,-3:].mean(1).max(), np.max(.5*z.max(1)+.5*z.mean(1)),a.max(2).mean(1).max())
 print(v[:,:,:,4].mean((0,1)))
