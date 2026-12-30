from phantom import *
import reconstruction as m
codec=__import__('bench').instrument()
for h,k in [(10,0),(10,1),(10,2)]:
 args,p,G=scene(h,k,codec)
 tr,l=m.measure(*args)
 g=np.where(args[1],0,12/(1+np.exp(-l)))
 x=m.estimate(codec,tr,g,args[-1])
 print(h,k,metrics(codec,p,G,args[1],g,x),bins(x)-bins(p),(p-x).std())
 i=abs(g-G).argmax()
 raw,w,soft,data,gl=m.separate(*args)
 print(i,g.flat[i],G.flat[i],soft[:,i].sum(),np.corrcoef(gl[:,i],p)[0,1],np.std(gl[:,i]),np.percentile(data[:,i],[0,25,75,100]))
