import json,sys,numpy as np
for path in sys.argv[1:]:
 d=json.load(open(path))
 print(path,d.get('failure'),d['counts'],d['peak_bytes'])
 if 'frames' not in d: continue
 a=np.array(d['frames'])
 b=np.array([a.mean((0,1)),a.reshape(10,-1,6).mean(1).max(0),a.mean(1).max(0)])
 print(b)
 print('margin',np.round(100*(1-b/np.array([d['cases'][k]['limits'] for k in [-1,20,0]])),2))
 print('max',a.max((0,1)))
