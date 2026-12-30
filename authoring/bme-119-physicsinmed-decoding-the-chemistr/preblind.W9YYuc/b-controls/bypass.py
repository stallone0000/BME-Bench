import numpy as np,sys
with np.load(sys.argv[1]) as r:
    d=r['nominal']
    y=np.zeros((2*len(d),15))
    y[:,1]=.06*np.repeat(d.cumsum(),2)
    y[:,0]=np.maximum(0,r['target']-2*y[:,1])
    y[:,2]=10**(6-r['ph'])
    f=np.zeros((len(y),3))
    np.savez(sys.argv[2],dose=d,state=y,flux=f,speed=f)
