from sessions import session
import numpy as np, utils, torch, model,dataset
refs,bg,geo,r,x,g=session(8)
centers,clips,f=utils.acquire(utils.source_model(),torch.from_numpy(x))
w=dataset.Calibration(refs,bg,geo).estimate()
p=utils.decode(len(x),centers,model.infer(w,bg,len(x),centers,clips))
for t,u in p:
 if not np.any((abs(g[:,0]-t)<=6)&(g[:,1]==u)):
  a=x[t-16:t+17]
  m=np.median(a,axis=1)
  print(t,u,'near',min(abs(g[:,0]-t)), 'range',np.round([a.min(),a.max(),m.min(),m.max(),a[abs(m).argmax()].std()]))
for i in np.where(abs(centers-33348)<19)[0]:
 m=np.median(clips[i],1)
 print(centers[i],abs(m).argmax(),m.min(),m.max(),m.round().astype(int))
