import json,numpy as np
rows=[]
for name in ['profile/dev1','calibration2','initial/fresh1','profile/fresh1','final-validation']:
 r=json.load(open('/runs/'+name+'/results.json'))
 sc=np.array([list(c['details']['metrics'].values()) for c in r['cases'] if c['family']=='invariants'])
 q=next(c['details'].get('Q') for c in r['cases'] if c['name']=='worst_regime')
 if q is None:q=[.56]*3+[.522]*3+[.557]*3+[.565]*3
 rows.append((sc,(sc*np.array(q)[:,None]).reshape(4,3,5)))
for i,(x,y) in enumerate(rows):
 for j,(u,v) in enumerate(rows):
  if j<=i:continue
  print(i,j,(x.mean(0)+u.mean(0))/2,np.sqrt((y**2+v**2).mean(1)/2).max(0))
