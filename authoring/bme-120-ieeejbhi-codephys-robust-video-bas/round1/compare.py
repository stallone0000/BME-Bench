import numpy as np,sys,json
np.set_printoptions(precision=5)
for path in sys.argv[1:]:
 r=json.load(open(path))
 v=np.array([x['epochs'] for x in r['cases'] if 'epochs' in x]).reshape(6,-1,3,6)
 print(path.split('/')[-2], 'mean',v.mean((0,1,2)))
 for a in [v.max(2).mean(1),v.max((1,2)), (v.max(2)+v.mean(2)).max(1)/2, np.sqrt((v**2).mean(2)).max(1),np.sort(v.reshape(6,-1,6),axis=1)[:,-4:].mean(1)]:
  print(a.max(0))
