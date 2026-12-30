import numpy as np,ctypes as ct,time,sys
lib=ct.CDLL('/tmp/opt.so')
z=np.load('cal.npy')
z=(z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),.15)
n=z.shape[1]; k=int(sys.argv[1])
for mode,r in [(0,64),(300,80)]:
 t=time.time()
 results=[]
 for f in z:
    a=(f*np.array([1.07,1.05,1.06,.86])[:,None,None]).reshape(n,-1)
    gram=a@a.T
    ids=np.empty(k,np.int32)
    lib.design(n,k,ct.c_void_p(gram.ctypes.data),ct.c_void_p(ids.ctypes.data),mode,r)
    results.append((f[ids].mean(0)**2).mean((1,2)))
 x=np.sqrt(np.array(results)).reshape(10,-1,4)
 print(mode,time.time()-t,flush=True)
 print(x.mean((0,1)),x.mean(1).round(4),flush=True)
