import sys,ctypes,time
sys.path.insert(0,'/test')
import panel,numpy as np
lib=ctypes.CDLL('/tmp/ref.so')
s=time.time()
z=[]
for i,(g,d) in enumerate(panel.panels(int(sys.argv[1]))):
 c,p,f=panel.audit(lib,d)
 z.append(f)
 if i%20==19:print(g,round(time.time()-s,2),np.round(np.std(z[-20:],axis=(0,1)).mean((1,2)),3),flush=True)
np.save('/work/cal.npy',z)
