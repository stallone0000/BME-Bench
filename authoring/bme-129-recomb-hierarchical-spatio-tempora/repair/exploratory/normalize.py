from stats import *
a,b,c=[stats(f)[0] for f in ['fast/dev.log','validation.log','fast/unseen.log']]
d=[max(x,y) for x,y in zip(a,b)]
w=[5,4,6,5,5,4,6,5,4,6,5,4]
for data in [d,c]:
 for j in range(6):
  factor=[(width/5 if j in (0,2,3) else 1) for width in w]
  print(j,max((row[j]/factor[i],i) for i,row in enumerate(data)))
