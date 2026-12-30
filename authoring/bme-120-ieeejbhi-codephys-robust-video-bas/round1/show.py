import numpy as np,sys,json
for path in sys.argv[1:]:
 r=json.load(open(path))
 print(path,r['counts'],r['stats'])
 v=np.array([x['epochs'] for x in r['cases'] if 'epochs' in x])
 if not v.size:
  print(r['cases'][-1])
  continue
 v=v.reshape(6,-1,3,6)
 np.set_printoptions(precision=5,suppress=True)
 print('pooled',v.mean((0,1,2)),'\nby epoch\n',v.mean((0,1)),'\nregime\n',v.max(2).mean(1),'\nworst ',v.max(2).mean(1).max(0),'\nmax   ',v.max((0,1,2)))
 print('physical fails', sum(not x['pass'] for x in r['cases'] if 'epochs' in x))
