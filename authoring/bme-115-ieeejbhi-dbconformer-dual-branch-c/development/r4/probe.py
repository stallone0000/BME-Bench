import numpy as np,alignment,phantom,concurrent.futures as cf
def run(i):
 s=alignment.Stream()
 vals=[]
 for p,X,G in phantom.session(i):
    x,g,z=s.step(p)
    u=~p['valid']
    vals.append([np.mean((x-X)**2)/np.mean(X**2), np.mean((x-X)[u]**2)/np.mean(X[u]**2),np.mean((g-G)**2)])
 print(i,np.sqrt(np.mean(vals,0)),flush=True)
 return vals
with cf.ProcessPoolExecutor(2) as pool: print(np.sqrt(np.mean(list(pool.map(run,range(12))),(0,1))))
