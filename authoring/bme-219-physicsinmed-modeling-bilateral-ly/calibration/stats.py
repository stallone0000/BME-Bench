import numpy as np,sys
for f in sys.argv[1:]:
 x=np.loadtxt(f); k=x[:,1:2]
 v=np.c_[100*x[:,3:6]/k**2,x[:,6]/k[:,0],x[:,-1]]
 g=v.reshape(12,-1,5).mean(1)
 print(f,np.round(g,4),np.round(g.mean(0),5),np.round(g.max(0),5),sep='\n')
