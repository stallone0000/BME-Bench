from freeze import *
for i,group in enumerate(zip(rows('dev0'),rows('dev1'),rows('unseen0'))):
 for j,(x,y,z) in enumerate(zip(*group)):
  cap=(x+y+z)/3/(.817 if i==0 else .804)
  cap=max(x/.842,z/.848,min(x/.762,z/.762,cap))
  limits[i][j]=float(f'{cap:.4g}')
write(limits)
